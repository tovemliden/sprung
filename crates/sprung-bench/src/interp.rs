//! Trained sub-pel interpolation for the ladder: one non-separable 6x6
//! filter per quarter-pel phase (15 phases; phase (0, 0) is a plain copy),
//! applied to the integer-pel neighbourhood rows/cols -2..=3 around the
//! floor position. Trained by least squares, offline on clips or online on
//! decoded frames.

use sprung::Plane;

pub const T: usize = 6;
pub const N: usize = T * T;

#[derive(Clone)]
pub struct Interp {
    /// Weights per phase `fy * 4 + fx`, row-major over the 6x6 window.
    pub w: Vec<[f32; N]>,
}

impl Interp {
    pub fn bilinear() -> Interp {
        let w = (0..16)
            .map(|ph| {
                let (fx, fy) = ((ph % 4) as f32 / 4.0, (ph / 4) as f32 / 4.0);
                let mut k = [0f32; N];
                k[2 * T + 2] = (1.0 - fx) * (1.0 - fy);
                k[2 * T + 3] = fx * (1.0 - fy);
                k[3 * T + 2] = (1.0 - fx) * fy;
                k[3 * T + 3] = fx * fy;
                k
            })
            .collect();
        Interp { w }
    }

    pub fn save(&self, path: &str) {
        let s: Vec<String> = self.w.iter().map(|k| k.iter().map(|v| format!("{v:.6}")).collect::<Vec<_>>().join(" ")).collect();
        std::fs::write(path, s.join("\n") + "\n").unwrap();
    }

    pub fn load(path: &str) -> Interp {
        let w = std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|l| {
                let v: Vec<f32> = l.split_whitespace().map(|x| x.parse().unwrap()).collect();
                std::array::from_fn(|i| v[i])
            })
            .collect();
        Interp { w }
    }

    /// Prediction of luma pixel (x, y) displaced by quarter-pel `mv`.
    #[inline]
    pub fn px(&self, p: &Plane, x: usize, y: usize, mv: (i32, i32)) -> f32 {
        let (ix, iy) = (x as i32 + (mv.0 >> 2), y as i32 + (mv.1 >> 2));
        let ph = ((mv.1 & 3) * 4 + (mv.0 & 3)) as usize;
        if ph == 0 {
            let cx = ix.clamp(0, p.width as i32 - 1) as usize;
            let cy = iy.clamp(0, p.height as i32 - 1) as usize;
            return p.at(cx, cy) as f32;
        }
        let k = &self.w[ph];
        let win = window(p, ix, iy);
        let mut s = 0.0;
        for i in 0..N {
            s += k[i] * win[i];
        }
        s
    }
}

/// The 6x6 integer-pel window with top-left (ix - 2, iy - 2), edge-clamped.
#[inline]
pub fn window(p: &Plane, ix: i32, iy: i32) -> [f32; N] {
    let (w, h) = (p.width as i32, p.height as i32);
    let mut out = [0f32; N];
    if ix >= 2 && iy >= 2 && ix + 3 < w && iy + 3 < h {
        for r in 0..T {
            let o = (iy - 2 + r as i32) as usize * p.stride + (ix - 2) as usize;
            for c in 0..T {
                out[r * T + c] = p.data[o + c] as f32;
            }
        }
    } else {
        for r in 0..T {
            let yy = (iy - 2 + r as i32).clamp(0, h - 1) as usize;
            for c in 0..T {
                let xx = (ix - 2 + c as i32).clamp(0, w - 1) as usize;
                out[r * T + c] = p.at(xx, yy) as f32;
            }
        }
    }
    out
}

/// Least-squares normal equations per phase.
#[derive(Clone)]
pub struct Stats {
    pub a: Vec<Vec<f64>>,
    pub b: Vec<[f64; N]>,
    pub n: Vec<f64>,
}

impl Stats {
    pub fn new() -> Stats {
        Stats { a: vec![vec![0.0; N * N]; 16], b: vec![[0.0; N]; 16], n: vec![0.0; 16] }
    }

    #[inline]
    pub fn add(&mut self, ph: usize, x: &[f32; N], y: f32) {
        let a = &mut self.a[ph];
        for i in 0..N {
            let xi = x[i] as f64;
            if xi == 0.0 {
                continue;
            }
            let row = &mut a[i * N..i * N + N];
            for j in i..N {
                row[j] += xi * x[j] as f64;
            }
            self.b[ph][i] += xi * y as f64;
        }
        self.n[ph] += 1.0;
    }

    pub fn merge(&mut self, o: &Stats) {
        for ph in 0..16 {
            for i in 0..N * N {
                self.a[ph][i] += o.a[ph][i];
            }
            for i in 0..N {
                self.b[ph][i] += o.b[ph][i];
            }
            self.n[ph] += o.n[ph];
        }
    }

    pub fn scale(&mut self, f: f64) {
        for ph in 0..16 {
            self.a[ph].iter_mut().for_each(|v| *v *= f);
            self.b[ph].iter_mut().for_each(|v| *v *= f);
            self.n[ph] *= f;
        }
    }

    /// Solve each phase with a ridge pull of strength `rho` (per sample,
    /// relative to the mean diagonal) towards `prior`. Phases with fewer
    /// than `min_n` samples keep the prior.
    pub fn solve(&self, prior: &Interp, rho: f64, min_n: f64) -> Interp {
        let mut out = prior.clone();
        for ph in 1..16 {
            if self.n[ph] < min_n {
                continue;
            }
            let mut a = self.a[ph].clone();
            for i in 0..N {
                for j in 0..i {
                    a[i * N + j] = a[j * N + i];
                }
            }
            let diag: f64 = (0..N).map(|i| a[i * N + i]).sum::<f64>() / N as f64;
            let r = rho * diag + 1e-6;
            let mut b = self.b[ph];
            for i in 0..N {
                a[i * N + i] += r;
                b[i] += r * prior.w[ph][i] as f64;
            }
            if let Some(w) = solve_n(a, b.to_vec()) {
                // Unit DC gain: an interpolation filter must not change
                // brightness (else one flash frame teaches a gain).
                let sum: f64 = w.iter().sum();
                out.w[ph] = std::array::from_fn(|i| (w[i] / sum) as f32);
            }
        }
        out
    }
}

impl Default for Stats {
    fn default() -> Self {
        Self::new()
    }
}

/// Gaussian elimination with partial pivoting on an n x n row-major system.
pub fn solve_n(mut a: Vec<f64>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for i in 0..n {
        let p = (i..n).max_by(|&x, &y| a[x * n + i].abs().total_cmp(&a[y * n + i].abs()))?;
        if a[p * n + i].abs() < 1e-12 {
            return None;
        }
        if p != i {
            for c in 0..n {
                a.swap(i * n + c, p * n + c);
            }
            b.swap(i, p);
        }
        for r in i + 1..n {
            let f = a[r * n + i] / a[i * n + i];
            if f != 0.0 {
                for c in i..n {
                    a[r * n + c] -= f * a[i * n + c];
                }
                b[r] -= f * b[i];
            }
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let s: f64 = (i + 1..n).map(|c| a[i * n + c] * x[c]).sum();
        x[i] = (b[i] - s) / a[i * n + i];
    }
    Some(x)
}
