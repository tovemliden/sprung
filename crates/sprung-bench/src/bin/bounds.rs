//! Rate bounds for P-frames of a clip under an explicit model.
//!
//! Model: each 8x8 block of the prediction residual (luma and both chroma
//! planes) is transformed with the orthonormal DCT-II. Coefficients are
//! grouped into components (plane, energy class, frequency); the
//! components are treated as independent, each with its measured variance.
//!
//! For each requested per-plane distortion (MSE) triple this prints, in
//! bits per frame (frames 1.., frame 0 is the reference for frame 1):
//! * `gauss`: reverse water-filling with Gaussian components. A Gaussian has
//!   the largest R(D) for a given variance, so this upper-bounds R(D) of the
//!   independent-component model.
//! * `slb`:   Shannon lower bound with entropy powers from a Laplacian fit
//!   (capped at the variance): a lower bound if the marginals are Laplacian.
//! * `ecsq`:  achievable: uniform scalar quantizer (one step for all
//!   components) + ideal entropy coding of each component's levels.
//! * `side`:  empirical entropy of the side information (macroblock classes and,
//!   for motion prediction, the 16x16 motion vectors). Add it to the above.
//!
//! `bounds <clip.y4m> <zero|int16> <1|8 classes> <dy,du,dv> [...]`, JSON lines out.
//! With 8 classes, each macroblock's luma residual energy picks one of 8
//! log-spaced classes shared by its six 8x8 blocks (a non-stationary model).

#![allow(clippy::needless_range_loop)]

use sprung::Frame;
use sprung::y4m::Y4mReader;
use sprung_kernels::cpu::features;
use sprung_kernels::sad::sad16x16_for;
use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;

const CLASSES: usize = 8;
const COMPS: usize = 3 * CLASSES * 64;
const LMAX: i64 = 255;
const NQ: usize = 15;

fn qstep(k: usize) -> f64 {
    // 0.5 .. 64 in half-octave steps.
    2f64.powf(k as f64 / 2.0 - 1.0)
}

struct Stats {
    n: Vec<u64>,
    sumsq: Vec<f64>,
    sumabs: Vec<f64>,
    /// [q][comp][level + LMAX]
    hist: Vec<u32>,
    /// Extra bits for levels beyond +-LMAX (Elias-gamma estimate), per q.
    escape_bits: [f64; NQ],
    /// Quantization SSE per q and plane.
    sse: [[f64; 3]; NQ],
    class_counts: [u64; CLASSES],
    mv_counts: HashMap<(i32, i32), u64>,
    pixels: [u64; 3],
}

impl Stats {
    fn new() -> Self {
        Stats {
            n: vec![0; COMPS],
            sumsq: vec![0.0; COMPS],
            sumabs: vec![0.0; COMPS],
            hist: vec![0; NQ * COMPS * (2 * LMAX as usize + 1)],
            escape_bits: [0.0; NQ],
            sse: [[0.0; 3]; NQ],
            class_counts: [0; CLASSES],
            mv_counts: HashMap::new(),
            pixels: [0; 3],
        }
    }

    fn add_block(&mut self, plane: usize, class: usize, coefs: &[f64; 64]) {
        self.pixels[plane] += 64;
        for (f, &c) in coefs.iter().enumerate() {
            let comp = (plane * CLASSES + class) * 64 + f;
            self.n[comp] += 1;
            self.sumsq[comp] += c * c;
            self.sumabs[comp] += c.abs();
            for k in 0..NQ {
                let q = qstep(k);
                let l = (c / q).round();
                self.sse[k][plane] += (c - l * q).powi(2);
                let li = l as i64;
                if li.abs() > LMAX {
                    self.escape_bits[k] += 2.0 * (li.abs() as f64).log2() + 1.0;
                }
                let li = li.clamp(-LMAX, LMAX);
                let idx = (k * COMPS + comp) * (2 * LMAX as usize + 1) + (li + LMAX) as usize;
                self.hist[idx] += 1;
            }
        }
    }
}

fn entropy_bits(counts: impl Iterator<Item = u64> + Clone) -> f64 {
    let total: u64 = counts.clone().sum();
    if total == 0 {
        return 0.0;
    }
    counts
        .filter(|&c| c > 0)
        .map(|c| -(c as f64) * (c as f64 / total as f64).log2())
        .sum()
}

fn dct8() -> [[f64; 8]; 8] {
    std::array::from_fn(|k| {
        let a = if k == 0 {
            (1.0f64 / 8.0).sqrt()
        } else {
            (2.0f64 / 8.0).sqrt()
        };
        std::array::from_fn(|n| {
            a * ((2 * n + 1) as f64 * k as f64 * std::f64::consts::PI / 16.0).cos()
        })
    })
}

fn fdct(c: &[[f64; 8]; 8], x: &[f64; 64]) -> [f64; 64] {
    let mut t = [0.0; 64];
    for k in 0..8 {
        for j in 0..8 {
            t[k * 8 + j] = (0..8).map(|i| c[k][i] * x[i * 8 + j]).sum();
        }
    }
    std::array::from_fn(|i| (0..8).map(|j| t[(i / 8) * 8 + j] * c[i % 8][j]).sum())
}

/// Minimum total rate (bits) for total SSE budget `dist` over components
/// (count, variance, entropy power), via the Lagrangian per component:
/// either rate 0 at distortion var, or rate 1/2 log2(N/theta) at theta < N.
fn waterfill(comps: &[(f64, f64, f64)], dist: f64) -> f64 {
    let eval = |theta: f64| {
        let (mut r, mut d) = (0.0, 0.0);
        let lambda = 1.0 / (2.0 * std::f64::consts::LN_2 * theta); // dR/dD = -1/(2 ln2 D)
        for &(n, var, np) in comps {
            let zero = lambda * var;
            if theta < np {
                let cost = 0.5 * (np / theta).log2() + lambda * theta;
                if cost < zero {
                    r += n * 0.5 * (np / theta).log2();
                    d += n * theta;
                    continue;
                }
            }
            d += n * var;
        }
        (r, d)
    };
    let (mut lo, mut hi) = (1e-9f64, 1e9f64);
    for _ in 0..200 {
        let mid = (lo * hi).sqrt();
        if eval(mid).1 > dist {
            hi = mid
        } else {
            lo = mid
        }
    }
    eval(lo).0
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (path, pred) = (&args[0], args[1].as_str());
    assert!(
        pred == "zero" || pred == "int16",
        "predictor must be zero or int16"
    );
    let classes: usize = args[2].parse().unwrap();
    assert!(
        classes == 1 || classes == CLASSES,
        "classes must be 1 or {CLASSES}"
    );
    let targets: Vec<[f64; 3]> = args[3..]
        .iter()
        .map(|s| {
            let v: Vec<f64> = s.split(',').map(|x| x.parse().unwrap()).collect();
            [v[0], v[1], v[2]]
        })
        .collect();

    let mut rd = Y4mReader::new(BufReader::new(File::open(path).unwrap())).unwrap();
    let mut frames: Vec<Frame> = Vec::new();
    while let Some(b) = rd.next_frame().unwrap() {
        frames.push(Frame::from_i420(rd.width, rd.height, &b));
    }
    let sad = sad16x16_for(features().best());
    let c = dct8();
    let mut st = Stats::new();
    for t in 1..frames.len() {
        let (cur, prev) = (&frames[t], &frames[t - 1]);
        let (w, h) = (cur.y.width, cur.y.height);
        for by in (0..h).step_by(16) {
            for bx in (0..w).step_by(16) {
                let o = by * w + bx;
                let (mut mvx, mut mvy) = (0isize, 0isize);
                if pred == "int16" {
                    let mut best = u32::MAX;
                    for dy in -16isize..=16 {
                        for dx in -16isize..=16 {
                            let (x, y) = (bx as isize + dx, by as isize + dy);
                            if x < 0 || y < 0 || x + 16 > w as isize || y + 16 > h as isize {
                                continue;
                            }
                            let s = sad(
                                &cur.y.data[o..],
                                w,
                                &prev.y.data[y as usize * w + x as usize..],
                                w,
                            );
                            // Prefer shorter vectors on ties (cheaper to code).
                            if s < best
                                || (s == best && dx.abs() + dy.abs() < mvx.abs() + mvy.abs())
                            {
                                best = s;
                                (mvx, mvy) = (dx, dy);
                            }
                        }
                    }
                    *st.mv_counts.entry((mvx as i32, mvy as i32)).or_default() += 1;
                }
                // Luma: four 8x8 residual blocks; chroma: one per plane.
                let mut blocks: Vec<(usize, [f64; 64])> = Vec::with_capacity(6);
                for sub in 0..4 {
                    let (x0, y0) = (bx + (sub & 1) * 8, by + (sub >> 1) * 8);
                    let res: [f64; 64] = std::array::from_fn(|i| {
                        let (x, y) = (x0 + i % 8, y0 + i / 8);
                        let (px, py) = ((x as isize + mvx) as usize, (y as isize + mvy) as usize);
                        cur.y.at(x, y) as f64 - prev.y.at(px, py) as f64
                    });
                    blocks.push((0, fdct(&c, &res)));
                }
                // Chroma: one 8x8 per plane, vector halved (integer chroma pel).
                let (cmx, cmy) = (mvx >> 1, mvy >> 1);
                for (pi, (cp, pp)) in [(&cur.u, &prev.u), (&cur.v, &prev.v)]
                    .into_iter()
                    .enumerate()
                {
                    let (x0, y0) = (bx / 2, by / 2);
                    let res: [f64; 64] = std::array::from_fn(|i| {
                        let (x, y) = (x0 + i % 8, y0 + i / 8);
                        let px = (x as isize + cmx).clamp(0, cp.width as isize - 1) as usize;
                        let py = (y as isize + cmy).clamp(0, cp.height as isize - 1) as usize;
                        cp.at(x, y) as f64 - pp.at(px, py) as f64
                    });
                    blocks.push((pi + 1, fdct(&c, &res)));
                }
                // One energy class per macroblock (from luma), shared by its blocks.
                let class = if classes == 1 {
                    0
                } else {
                    let ms = blocks[..4]
                        .iter()
                        .flat_map(|b| b.1.iter())
                        .map(|c| c * c)
                        .sum::<f64>()
                        / 256.0;
                    if ms < 0.25 {
                        0
                    } else {
                        ((ms.log2().floor() as i64) + 3).clamp(1, CLASSES as i64 - 1) as usize
                    }
                };
                st.class_counts[class] += 1;
                for (p, b) in &blocks {
                    st.add_block(*p, class, b);
                }
            }
        }
    }
    let nframes = (frames.len() - 1) as f64;

    // Side information.
    let class_bits = entropy_bits(st.class_counts.iter().copied());
    let mv_bits = entropy_bits(st.mv_counts.values().copied());
    let side = (class_bits + mv_bits) / nframes;

    // Per-plane component lists and ECSQ curves.
    let mut comps: [Vec<(f64, f64, f64)>; 3] = Default::default();
    for p in 0..3 {
        for k in 0..CLASSES * 64 {
            let i = p * CLASSES * 64 + k;
            if st.n[i] == 0 {
                continue;
            }
            let n = st.n[i] as f64;
            let var = st.sumsq[i] / n;
            let b = st.sumabs[i] / n;
            let np = (2.0 * std::f64::consts::E * b * b / std::f64::consts::PI).min(var);
            comps[p].push((n, var, np));
        }
    }
    let width = 2 * LMAX as usize + 1;
    // ecsq[p][k] = (mse, bits)
    let ecsq: Vec<Vec<(f64, f64)>> = (0..3)
        .map(|p| {
            (0..NQ)
                .map(|k| {
                    let mut bits = 0.0;
                    for cc in 0..CLASSES * 64 {
                        let comp = p * CLASSES * 64 + cc;
                        let base = (k * COMPS + comp) * width;
                        bits += entropy_bits(st.hist[base..base + width].iter().map(|&x| x as u64));
                    }
                    // Escapes are not attributed per plane; charge them to luma.
                    if p == 0 {
                        bits += st.escape_bits[k];
                    }
                    (st.sse[k][p] / st.pixels[p] as f64, bits)
                })
                .collect()
        })
        .collect();
    let ecsq_at = |p: usize, d: f64| -> f64 {
        // Interpolate log(bits+1) linearly in log(mse).
        let pts = &ecsq[p];
        let (ld, lb) = (|x: f64| x.max(1e-9).ln(), |b: f64| (b + 1.0).ln());
        if d <= pts[0].0 {
            return pts[0].1; // finer than our finest step: report finest
        }
        for w in pts.windows(2) {
            if d >= w[0].0 && d <= w[1].0 {
                let t = (ld(d) - ld(w[0].0)) / (ld(w[1].0) - ld(w[0].0));
                return ((lb(w[0].1) + t * (lb(w[1].1) - lb(w[0].1))).exp() - 1.0).max(0.0);
            }
        }
        pts.last().unwrap().1
    };

    for tgt in &targets {
        let (mut gauss, mut slb, mut e) = (0.0, 0.0, 0.0);
        for p in 0..3 {
            let dist = tgt[p] * st.pixels[p] as f64;
            // Entropy power = variance gives the Gaussian (upper) bound.
            let gc: Vec<_> = comps[p].iter().map(|&(n, v, _)| (n, v, v)).collect();
            gauss += waterfill(&gc, dist);
            slb += waterfill(&comps[p], dist);
            e += ecsq_at(p, tgt[p]);
        }
        println!(
            "{{\"dy\":{},\"du\":{},\"dv\":{},\"gauss\":{:.1},\"slb\":{:.1},\"ecsq\":{:.1},\"side\":{:.1},\"mv_bits\":{:.1},\"class_bits\":{:.1}}}",
            tgt[0],
            tgt[1],
            tgt[2],
            gauss / nframes,
            slb / nframes,
            e / nframes,
            side,
            mv_bits / nframes,
            class_bits / nframes
        );
    }
}
