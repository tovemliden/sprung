//! Trained 8x8 transforms for the ladder: a non-separable 64x64 KLT (the
//! eigenvectors of the residual covariance), one per transform set, rows
//! sorted by decreasing variance. Applied as one 64x64 matrix-vector
//! product per block (the shape AMX accelerates).

pub const M: usize = 64;

/// Residual second moments per transform set.
#[derive(Clone)]
pub struct Cov {
    pub s: Vec<[f64; M * M]>,
    pub n: Vec<f64>,
}

impl Cov {
    pub fn new(sets: usize) -> Cov {
        Cov { s: vec![[0.0; M * M]; sets], n: vec![0.0; sets] }
    }

    #[inline]
    pub fn add(&mut self, set: usize, x: &[f32; M]) {
        let s = &mut self.s[set];
        for i in 0..M {
            let xi = x[i] as f64;
            if xi == 0.0 {
                continue;
            }
            for j in i..M {
                s[i * M + j] += xi * x[j] as f64;
            }
        }
        self.n[set] += 1.0;
    }

    pub fn merge(&mut self, o: &Cov) {
        for k in 0..self.s.len() {
            for i in 0..M * M {
                self.s[k][i] += o.s[k][i];
            }
            self.n[k] += o.n[k];
        }
    }

    pub fn scale(&mut self, f: f64) {
        for k in 0..self.s.len() {
            self.s[k].iter_mut().for_each(|v| *v *= f);
            self.n[k] *= f;
        }
    }

    /// Full symmetric matrix of set `k`, plus `prior_w` times `prior`'s
    /// covariance (a pull towards a known transform's statistics).
    pub fn matrix(&self, k: usize) -> Vec<f64> {
        let mut a = vec![0.0; M * M];
        for i in 0..M {
            for j in i..M {
                a[i * M + j] = self.s[k][i * M + j];
                a[j * M + i] = self.s[k][i * M + j];
            }
        }
        a
    }
}

/// Orthonormal transform: `rows[k]` is basis vector k.
#[derive(Clone)]
pub struct Klt {
    pub rows: Vec<[f32; M]>,
}

impl Klt {
    pub fn from_dct(c: &[[f32; 8]; 8]) -> Klt {
        let rows = (0..M)
            .map(|k| {
                let (u, v) = (k / 8, k % 8);
                std::array::from_fn(|i| c[u][i / 8] * c[v][i % 8])
            })
            .collect();
        Klt { rows }
    }

    /// Eigenvectors of the symmetric matrix `a`, by decreasing eigenvalue.
    pub fn from_cov(a: Vec<f64>) -> Klt {
        let (vals, vecs) = jacobi(a);
        let mut idx: Vec<usize> = (0..M).collect();
        idx.sort_by(|&x, &y| vals[y].total_cmp(&vals[x]));
        let rows = idx.iter().map(|&k| std::array::from_fn(|i| vecs[i * M + k] as f32)).collect();
        Klt { rows }
    }

    #[inline]
    pub fn forward(&self, x: &[f32; M]) -> [f32; M] {
        std::array::from_fn(|k| {
            let r = &self.rows[k];
            let mut s = 0.0;
            for i in 0..M {
                s += r[i] * x[i];
            }
            s
        })
    }

    #[inline]
    pub fn inverse(&self, y: &[f32; M]) -> [f32; M] {
        let mut x = [0f32; M];
        for k in 0..M {
            if y[k] == 0.0 {
                continue;
            }
            let r = &self.rows[k];
            for i in 0..M {
                x[i] += r[i] * y[k];
            }
        }
        x
    }

    pub fn save(sets: &[Klt], path: &str) {
        let mut s = String::new();
        for t in sets {
            for r in &t.rows {
                s += &r.iter().map(|v| format!("{v:.7}")).collect::<Vec<_>>().join(" ");
                s += "\n";
            }
        }
        std::fs::write(path, s).unwrap();
    }

    pub fn load(path: &str) -> Vec<Klt> {
        let rows: Vec<[f32; M]> = std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|l| {
                let v: Vec<f32> = l.split_whitespace().map(|x| x.parse().unwrap()).collect();
                std::array::from_fn(|i| v[i])
            })
            .collect();
        rows.chunks(M).map(|c| Klt { rows: c.to_vec() }).collect()
    }
}

/// Cyclic Jacobi eigenvalue algorithm for a symmetric n x n matrix (n = 64).
/// Returns (eigenvalues, eigenvectors as columns, row-major).
pub fn jacobi(mut a: Vec<f64>) -> (Vec<f64>, Vec<f64>) {
    let n = M;
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..50 {
        let off: f64 = (0..n).flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j))).map(|(i, j)| a[i * n + j].powi(2)).sum();
        let tot: f64 = a.iter().map(|x| x * x).sum();
        if off <= 1e-22 * tot.max(1e-300) {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (akp, akq) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    ((0..n).map(|i| a[i * n + i]).collect(), v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jacobi_diagonalises() {
        // Random symmetric matrix: A v = lambda v for each column.
        let mut s = 12345u64;
        let mut r = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f64 / (1u64 << 31) as f64) - 0.5
        };
        let mut a = vec![0.0; M * M];
        for i in 0..M {
            for j in i..M {
                let x = r();
                a[i * M + j] = x;
                a[j * M + i] = x;
            }
        }
        let (vals, v) = jacobi(a.clone());
        for k in 0..M {
            for i in 0..M {
                let av: f64 = (0..M).map(|j| a[i * M + j] * v[j * M + k]).sum();
                assert!((av - vals[k] * v[i * M + k]).abs() < 1e-8);
            }
        }
    }
}
