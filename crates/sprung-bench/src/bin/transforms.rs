//! Which transform suits our residuals? For each clip, collect motion-
//! compensated residuals (best integer vector within +-16 vs the previous
//! source frame, 16x16 blocks; unchanged blocks excluded as they would be
//! skipped), then for each orthonormal transform sweep a uniform quantizer
//! and estimate rate as per-coefficient-position zero-order entropy.
//! Distortion = coefficient-domain MSE (= pixel MSE for orthonormal
//! transforms). Prints BD-rate vs the 8x8 DCT.
//!
//! `cargo run --release -p sprung-bench --bin transforms -- clip.y4m ...`

#![allow(clippy::needless_range_loop)]

use sprung::Frame;
use sprung::y4m::Y4mReader;
use sprung_kernels::cpu::features;
use sprung_kernels::sad::sad16x16_for;
use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;

const R: isize = 16;

fn dct_matrix(n: usize) -> Vec<f64> {
    let mut m = vec![0.0; n * n];
    for k in 0..n {
        let a = if k == 0 {
            (1.0 / n as f64).sqrt()
        } else {
            (2.0 / n as f64).sqrt()
        };
        for i in 0..n {
            m[k * n + i] =
                a * ((2 * i + 1) as f64 * k as f64 * std::f64::consts::PI / (2 * n) as f64).cos();
        }
    }
    m
}

fn wht_matrix(n: usize) -> Vec<f64> {
    let s = 1.0 / (n as f64).sqrt();
    (0..n * n)
        .map(|x| {
            if ((x / n) & (x % n)).count_ones().is_multiple_of(2) {
                s
            } else {
                -s
            }
        })
        .collect()
}

fn identity(n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|x| if x / n == x % n { 1.0 } else { 0.0 })
        .collect()
}

struct Tx {
    name: &'static str,
    n: usize,
    m: Vec<f64>,
}

/// Coefficients of all n x n sub-blocks of a 16x16 residual, tagged by position.
fn transform(t: &Tx, res: &[f64; 256], out: &mut Vec<(usize, f64)>) {
    let n = t.n;
    for sy in (0..16).step_by(n) {
        for sx in (0..16).step_by(n) {
            let mut tmp = vec![0.0; n * n];
            for k in 0..n {
                for j in 0..n {
                    tmp[k * n + j] = (0..n)
                        .map(|i| t.m[k * n + i] * res[(sy + i) * 16 + sx + j])
                        .sum();
                }
            }
            for k in 0..n {
                for l in 0..n {
                    let c: f64 = (0..n).map(|j| tmp[k * n + j] * t.m[l * n + j]).sum();
                    out.push((k * n + l, c));
                }
            }
        }
    }
}

fn rd_point(coefs: &[(usize, f64)], q: f64, pixels: usize) -> (f64, f64) {
    let mut hist: HashMap<(usize, i64), u64> = HashMap::new();
    let mut per_pos: HashMap<usize, u64> = HashMap::new();
    let mut sse = 0.0;
    for &(p, c) in coefs {
        let l = (c / q).round();
        sse += (c - l * q).powi(2);
        *hist.entry((p, l as i64)).or_default() += 1;
        *per_pos.entry(p).or_default() += 1;
    }
    let bits: f64 = hist
        .iter()
        .map(|(&(p, _), &k)| -(k as f64) * (k as f64 / per_pos[&p] as f64).log2())
        .sum();
    let mse = sse / pixels as f64;
    (
        bits / pixels as f64,
        10.0 * (255.0f64 * 255.0 / mse.max(1e-9)).log10(),
    )
}

fn main() {
    let sad = sad16x16_for(features().best());
    let txs = [
        Tx {
            name: "dct8",
            n: 8,
            m: dct_matrix(8),
        },
        Tx {
            name: "dct4",
            n: 4,
            m: dct_matrix(4),
        },
        Tx {
            name: "dct16",
            n: 16,
            m: dct_matrix(16),
        },
        Tx {
            name: "wht8",
            n: 8,
            m: wht_matrix(8),
        },
        Tx {
            name: "none",
            n: 1,
            m: identity(1),
        },
    ];
    print!("| clip | residual blocks |");
    for t in &txs[1..] {
        print!(" {} vs dct8 |", t.name);
    }
    println!("\n|---|---:|{}", "---:|".repeat(txs.len() - 1));
    for path in std::env::args().skip(1) {
        let mut rd = Y4mReader::new(BufReader::new(File::open(&path).unwrap())).unwrap();
        let mut frames: Vec<Frame> = Vec::new();
        while let Some(b) = rd.next_frame().unwrap() {
            frames.push(Frame::from_i420(rd.width, rd.height, &b));
        }
        let (w, h) = (frames[0].y.width, frames[0].y.height);
        let mut residuals: Vec<[f64; 256]> = Vec::new();
        for t in 1..frames.len() {
            let (cur, prev) = (&frames[t].y.data, &frames[t - 1].y.data);
            for by in (0..h).step_by(16) {
                for bx in (0..w).step_by(16) {
                    let o = by * w + bx;
                    if sad(&cur[o..], w, &prev[o..], w) <= 2 * 256 {
                        continue; // unchanged: would be skipped
                    }
                    let mut best = (u32::MAX, o);
                    for dy in -R..=R {
                        for dx in -R..=R {
                            let (x, y) = (bx as isize + dx, by as isize + dy);
                            if x < 0 || y < 0 || x + 16 > w as isize || y + 16 > h as isize {
                                continue;
                            }
                            let q = y as usize * w + x as usize;
                            let s = sad(&cur[o..], w, &prev[q..], w);
                            if s < best.0 {
                                best = (s, q);
                            }
                        }
                    }
                    residuals.push(std::array::from_fn(|i| {
                        cur[o + (i / 16) * w + i % 16] as f64
                            - prev[best.1 + (i / 16) * w + i % 16] as f64
                    }));
                }
            }
        }
        let name = std::path::Path::new(&path)
            .file_stem()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        print!("| {name} | {} |", residuals.len());
        if residuals.is_empty() {
            println!();
            continue;
        }
        let pixels = residuals.len() * 256;
        let qs: Vec<f64> = (2..12).map(|k| 2f64.powf(k as f64 / 2.0)).collect();
        let curves: Vec<Vec<(f64, f64)>> = txs
            .iter()
            .map(|t| {
                let mut coefs = Vec::with_capacity(pixels);
                for r in &residuals {
                    transform(t, r, &mut coefs);
                }
                qs.iter().map(|&q| rd_point(&coefs, q, pixels)).collect()
            })
            .collect();
        for c in &curves[1..] {
            print!(" {:+.1}% |", bd_rate(&curves[0], c));
        }
        println!();
    }
}

/// BD-rate (%) of `test` vs `refc`, points (bits/pixel, PSNR dB); cubic fit of
/// log-rate over the overlapping PSNR range.
fn bd_rate(refc: &[(f64, f64)], test: &[(f64, f64)]) -> f64 {
    fn fit(pts: &[(f64, f64)]) -> [f64; 4] {
        let mut a = [[0.0; 5]; 4];
        for &(r, p) in pts {
            let lr = r.max(1e-6).log10();
            for i in 0..4 {
                for j in 0..4 {
                    a[i][j] += p.powi((i + j) as i32);
                }
                a[i][4] += lr * p.powi(i as i32);
            }
        }
        for i in 0..4 {
            let piv = (i..4)
                .max_by(|&x, &y| a[x][i].abs().total_cmp(&a[y][i].abs()))
                .unwrap();
            a.swap(i, piv);
            for r in 0..4 {
                if r != i {
                    let f = a[r][i] / a[i][i];
                    for c in 0..5 {
                        a[r][c] -= f * a[i][c];
                    }
                }
            }
        }
        std::array::from_fn(|i| a[i][4] / a[i][i])
    }
    let int = |c: &[f64; 4], lo: f64, hi: f64| {
        let f = |t: f64| {
            (0..4)
                .map(|i| c[i] * t.powi(i as i32 + 1) / (i as f64 + 1.0))
                .sum::<f64>()
        };
        f(hi) - f(lo)
    };
    let range = |v: &[(f64, f64)]| {
        let ps = v.iter().filter(|p| p.0 > 0.01).map(|p| p.1);
        (
            ps.clone().fold(f64::INFINITY, f64::min),
            ps.fold(f64::NEG_INFINITY, f64::max),
        )
    };
    let (a0, a1) = range(refc);
    let (b0, b1) = range(test);
    let (lo, hi) = (a0.max(b0), a1.min(b1));
    if lo >= hi {
        return f64::NAN;
    }
    let keep = |v: &[(f64, f64)]| v.iter().copied().filter(|p| p.0 > 0.01).collect::<Vec<_>>();
    let (cr, ct) = (fit(&keep(refc)), fit(&keep(test)));
    (10f64.powf((int(&ct, lo, hi) - int(&cr, lo, hi)) / (hi - lo)) - 1.0) * 100.0
}
