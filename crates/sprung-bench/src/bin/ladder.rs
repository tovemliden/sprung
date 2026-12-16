//! Closed-loop "model codec" ladder: what is each prediction tool worth?
//!
//! For a quantizer step `q`, every P-frame is coded against the codec's own
//! reconstruction of the previous frame (closed loop, as a real decoder
//! would see it). Per 16x16 macroblock a predictor is chosen; the residual
//! (luma 4x 8x8, chroma 1x 8x8 per plane) is DCT'd (orthonormal), quantized
//! with step `q` (deadzone rounding 1/3), and reconstructed. Rate = ideal
//! entropy of a coded-block flag per (plane, class) + of the quantized levels
//! of coded blocks per component (plane, 8 macroblock energy classes,
//! frequency) + side information at empirical entropy (block modes, motion
//! vector differences vs a median predictor, classes, 6x16 bits per frame of
//! global motion parameters). Frame 0 is taken as perfectly known.
//!
//! Predictor sets (each adds to the previous where noted):
//! * `zero`:   previous reconstruction, no motion
//! * `int`:    integer motion vector, full search +-16
//! * `qpel`:   `int` refined to quarter-pel (bilinear interpolation)
//! * `global`: `qpel` or a per-frame affine (global) motion model
//! * `bg`:     `qpel` or a background reference: per-pixel median of the last
//!   15 reconstructed frames (a decoder can compute it too)
//! * `all`:    `qpel`, global and background
//!
//! Series predictors ("delta from a series", not from one frame). The
//! decoder knows the motion field of every past frame, so from a block's
//! coded vector it can follow the block's trajectory back through frames
//! t-1, t-2, t-3, t-4 with no extra side information (block-constant
//! displacement per step). With x1..x3 the trajectory samples, a predictor is
//! `w1 x1 + w2 x2 + w3 x3`; each set below also keeps plain copy (`qpel`):
//! * `avg`:    copy or (x1 + x2) / 2 (temporal noise averaging)
//! * `extrap`: copy or 2 x1 - x2 (linear trend; the causal 3-frame DCT)
//! * `dct3d`:  copy or the causal 4-frame temporal DCT: x0 chosen so the
//!   window [x0..x3] has least energy in its two highest temporal
//!   frequencies (fixed weights)
//! * `series`: copy, avg, extrap or dct3d
//! * `back`:   copy or backward-adaptive least squares: weights fitted per
//!   block on the decoded history only (predict x1 from x2..x4), then
//!   applied to x1..x3. No side information.
//! * `lsq`:    copy or least-squares weights fitted on the current block,
//!   quantized to 1/32 and sent (entropy of the weights counted)
//! * `oracle`: as `lsq` but unquantized and free: an optimistic bound on any
//!   3-tap linear predictor along the trajectory
//! * `oracle_ms`: as `oracle`, but the x2 and x3 positions are also refined
//!   by a quarter-pel search against the current block (free): a bound for
//!   perfectly aligned 3-frame linear prediction
//!
//! Finer and non-block motion (each compared with `qpel`):
//! * `blk8`, `blk4`: `qpel`, or the macroblock split into 8x8 / 4x4 blocks,
//!   each with its own quarter-pel vector (coded against the macroblock's)
//! * `dense:R`: no blocks at all: a per-pixel motion field, bilinearly
//!   interpolated from nodes every 4 pixels, fitted to the current frame with
//!   a smoothness penalty R * q per pixel of deviation from the neighbours'
//!   mean, and free of charge (a ceiling for smooth, non-block motion)
//! * `wav:S:R[:G[:T]]`: the same field coded with a 3-level 5/3 wavelet per
//!   component, all coefficients quantized with step S pixels, entropy of
//!   the levels counted per subband (the decoder inverts it and warps).
//!   G: node spacing in pixels (4, 8 or 16; default 4). T = 1: code the
//!   field's change from the previous frame's decoded field.
//!   `dense:R[:G]` takes the same spacing.
//! * `mesh:G[:R]`: the `dense:R:G` field (its nodes are on the quarter-pel
//!   grid) coded losslessly like block vectors: each node against the median of
//!   its left, top and top-right nodes, at empirical entropy.
//!
//! Cheaper motion (`qpel` prediction, only the vector coding changes):
//! * `mvp:C+C..`: each vector is coded against the best of several
//!   predictors, plus the index of the one used (entropy counted). The
//!   spatial median is always candidate 0; C adds `col` (the same block's
//!   vector in the previous frame), `proj` (previous frame's vectors moved
//!   forward one frame at constant velocity), `tm` (decoder-side template
//!   matching: the receiver searches the reference for the decoded 4-pixel
//!   strip above and left of the block). Every candidate is also tried as
//!   the vector itself, so a good guess costs only its index. `mvp:none`:
//!   the spatial median alone, also tried as the vector (fair baseline).
//!
//! Trained interpolation (suffix on any set, e.g. `mvp:none@aif`): luma
//! sub-pel prediction of block vectors uses 6x6 filters per quarter-pel
//! phase (`interp.rs`) instead of bilinear.
//! * `@aif`: filters trained offline (`ladder --train-aif out.txt clips..`),
//!   read from `$SPRUNG_AIF` (default `media/aif.txt`)
//! * `@online`: both ends refit the filters after every frame from decoded
//!   data only (previous reconstruction, transmitted vectors, new
//!   reconstruction), with exponential forgetting, starting from bilinear
//! * `@aif+online`: online refitting starting from the offline filters
//!
//! Trained transforms (suffix options, combinable with `+`): residual 8x8
//! blocks use a 64x64 KLT per transform set (luma, chroma) instead of the
//! DCT (`klt.rs`).
//! * `klt`: KLTs trained offline (`ladder --train-klt media/klt.txt clips..`),
//!   read from `$SPRUNG_KLT` (default `media/klt.txt`; covariances in
//!   `<file>.cov`)
//! * `kltonline`: both ends refit the KLT after every frame from the
//!   covariance of decoded residuals (forgetting 0.95 per frame), pulled
//!   towards the offline covariance when `klt` is also given, else starting
//!   from the DCT
//!
//! Also reported: `gauss`, the Gaussian reverse water-filling rate of the
//! run's own residual components at its achieved distortion.
//!
//! `ladder <clip.y4m> <pred,pred,...> <q,q,...>`, JSON lines out.

#![allow(clippy::needless_range_loop)]

use sprung::y4m::Y4mReader;
use sprung::{Frame, Plane};
use sprung_kernels::cpu::features;
use sprung_kernels::sad::sad16x16_for;
use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;

#[path = "../gap.rs"]
mod gap;
#[path = "../interp.rs"]
mod interp;
#[path = "../klt.rs"]
mod klt;
use klt::{Cov, Klt};
use interp::{Interp, Stats, window};

/// Options orthogonal to the predictor set.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
struct Opts {
    aif: bool,
    online: bool,
    klt: bool,
    kltonline: bool,
    /// Integer motion search: 0 full ±16, 1 fast (predicted candidates + ±1),
    /// 2 receiver-provided vectors (no search), 3 receiver vectors + sub-pel,
    /// 4 fast + sub-pel offset from a parabola through neighbouring integer SADs.
    search: u8,
    /// Training: collect residual covariances.
    collect: bool,
}

impl Opts {
    fn parse(s: &str) -> Opts {
        let mut o = Opts::default();
        for t in s.split('+') {
            match t {
                "aif" => o.aif = true,
                "online" => o.online = true,
                "klt" => o.klt = true,
                "kltonline" => o.kltonline = true,
                "fast" => o.search = 1,
                "rx" => o.search = 2,
                "rxr" => o.search = 3,
                "fastp" => o.search = 4,
                _ => panic!("unknown option {t}"),
            }
        }
        o
    }
    fn suffix(self) -> String {
        let v: Vec<&str> = [
            (self.aif, "aif"),
            (self.online, "online"),
            (self.klt, "klt"),
            (self.kltonline, "kltonline"),
            (self.search == 1, "fast"),
            (self.search == 2, "rx"),
            (self.search == 3, "rxr"),
            (self.search == 4, "fastp"),
        ]
        .iter()
        .filter(|e| e.0)
        .map(|e| e.1)
        .collect();
        if v.is_empty() { String::new() } else { format!("@{}", v.join("+")) }
    }
}

/// Online refit: per-frame forgetting factor and ridge pull towards the
/// starting filters (overridable by `SPRUNG_ONLINE_DECAY` / `_RIDGE`).
fn online_param(name: &str, default: f64) -> f64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn aif_path() -> String {
    std::env::var("SPRUNG_AIF").unwrap_or_else(|_| "media/aif.txt".to_string())
}

/// Offline training of the interpolation filters on source frames: integer
/// full search, then quarter-pel refinement with the current filters, then a
/// least-squares refit; three rounds. Frame pairs every 3 frames, every 4th
/// pixel of a block as a sample.
fn train_aif(paths: &[String], out: &str) {
    let clips: Vec<Vec<Frame>> = paths.iter().map(|p| load(p, 90)).collect();
    let sad = sad16x16_for(features().best());
    // Integer vectors, once.
    let ints: Vec<Vec<Vec<(i32, i32)>>> = clips
        .iter()
        .map(|fr| {
            (1..fr.len())
                .step_by(3)
                .map(|t| {
                    let (cur, prv) = (&fr[t].y, &fr[t - 1].y);
                    let (w, h) = (cur.width, cur.height);
                    let mut v = Vec::new();
                    for by in (0..h - 15).step_by(16) {
                        for bx in (0..w - 15).step_by(16) {
                            let o = by * w + bx;
                            let mut best = (sad(&cur.data[o..], w, &prv.data[o..], w), 0, 0);
                            for dy in -16i32..=16 {
                                for dx in -16i32..=16 {
                                    let (x, y) = (bx as i32 + dx, by as i32 + dy);
                                    if x < 0 || y < 0 || x + 16 > w as i32 || y + 16 > h as i32 {
                                        continue;
                                    }
                                    let s = sad(&cur.data[o..], w, &prv.data[y as usize * w + x as usize..], w);
                                    if s < best.0 {
                                        best = (s, dx, dy);
                                    }
                                }
                            }
                            v.push((best.1 * 4, best.2 * 4));
                        }
                    }
                    v
                })
                .collect()
        })
        .collect();
    let mut cur_f = Interp::bilinear();
    for round in 0..3 {
        let parts: Vec<(Stats, f64, f64)> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..4)
                .map(|th| {
                    let (clips, ints, f) = (&clips, &ints, &cur_f);
                    sc.spawn(move || {
                        let mut st = Stats::new();
                        let (mut sad_sum, mut cnt) = (0.0, 0.0);
                        for c in (th..clips.len()).step_by(4) {
                            let fr = &clips[c];
                            for (pi, t) in (1..fr.len()).step_by(3).enumerate() {
                                let (cur, prv) = (&fr[t].y, &fr[t - 1].y);
                                let w = cur.width;
                                for (k, &m0) in ints[c][pi].iter().enumerate() {
                                    let (bx, by) = ((k % (w / 16)) * 16, (k / (w / 16)) * 16);
                                    let cost = |m: (i32, i32)| -> f32 {
                                        (0..256).map(|i| (f.px(prv, bx + i % 16, by + i / 16, m) - cur.at(bx + i % 16, by + i / 16) as f32).abs()).sum()
                                    };
                                    let mut best = (cost(m0), m0);
                                    for step in [2, 1] {
                                        let c0 = best.1;
                                        for dy in -1..=1 {
                                            for dx in -1..=1 {
                                                let m = (c0.0 + dx * step, c0.1 + dy * step);
                                                let cc = cost(m);
                                                if cc < best.0 {
                                                    best = (cc, m);
                                                }
                                            }
                                        }
                                    }
                                    sad_sum += best.0 as f64;
                                    cnt += 256.0;
                                    let m = best.1;
                                    let ph = ((m.1 & 3) * 4 + (m.0 & 3)) as usize;
                                    if ph == 0 {
                                        continue;
                                    }
                                    for i in (0..256).filter(|i| i % 2 == 0 && (i / 16) % 2 == 0) {
                                        let (x, y) = (bx + i % 16, by + i / 16);
                                        let win = window(prv, x as i32 + (m.0 >> 2), y as i32 + (m.1 >> 2));
                                        st.add(ph, &win, cur.at(x, y) as f32);
                                    }
                                }
                            }
                        }
                        (st, sad_sum, cnt)
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut st = Stats::new();
        let (mut s, mut n) = (0.0, 0.0);
        for (p, a, b) in &parts {
            st.merge(p);
            s += a;
            n += b;
        }
        eprintln!("round {round}: mean abs error {:.4} with current filters; samples per phase {:?}", s / n, st.n.iter().map(|v| *v as u64).collect::<Vec<_>>());
        cur_f = st.solve(&cur_f, 1e-4, 1000.0);
    }
    cur_f.save(out);
}

fn klt_path() -> String {
    std::env::var("SPRUNG_KLT").unwrap_or_else(|_| "media/klt.txt".to_string())
}

/// Offline KLT training: code each training clip with the base model at
/// q = 9, collect residual covariances per transform set, eigendecompose.
fn train_klt(paths: &[String], out: &str) {
    let covs: Vec<(Cov, Vec<[f32; 64]>)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..4)
            .map(|th| {
                sc.spawn(move || {
                    let mut c = Cov::new(KLT_SETS);
                    let mut smp = Vec::new();
                    for p in paths.iter().skip(th).step_by(4) {
                        let fr = load(p, 90);
                        let opts = Opts { collect: true, ..Opts::default() };
                        let r = encode(&fr, Pred::Mvp(0), 9.0, opts);
                        c.merge(&r.cov);
                        smp.extend(r.samples);
                    }
                    (c, smp)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut c = Cov::new(KLT_SETS);
    let mut samples: Vec<[f32; 64]> = Vec::new();
    for (x, smp) in &covs {
        c.merge(x);
        samples.extend_from_slice(smp);
    }
    kmeans_report(&samples);
    let sets: Vec<Klt> = (0..KLT_SETS).map(|k| Klt::from_cov(c.matrix(k))).collect();
    // Energy compaction vs the DCT, for the log.
    let dct = Klt::from_dct(&dct8());
    for k in 0..KLT_SETS {
        let a = c.matrix(k);
        let var = |t: &Klt| -> Vec<f64> {
            let mut v: Vec<f64> = t
                .rows
                .iter()
                .map(|r| (0..64).map(|i| (0..64).map(|j| r[i] as f64 * a[i * 64 + j] * r[j] as f64).sum::<f64>()).sum::<f64>() / c.n[k])
                .collect();
            v.sort_by(|x, y| y.total_cmp(x));
            v
        };
        // Coding gain proxy: mean log variance (Gaussian high-rate bits).
        let lg = |v: &[f64]| v.iter().map(|x| x.max(1e-6).log2()).sum::<f64>() / 128.0;
        eprintln!("set {k}: {} blocks; Gaussian high-rate gain of KLT over DCT {:.3} bits/coefficient", c.n[k], lg(&var(&dct)) - lg(&var(&sets[k])));
    }
    Klt::save(&sets, out);
    let mut cs = String::new();
    for k in 0..KLT_SETS {
        let a = c.matrix(k);
        cs += &a.iter().map(|v| format!("{:.6e}", v / c.n[k])).collect::<Vec<_>>().join(" ");
        cs += "\n";
    }
    std::fs::write(format!("{out}.cov"), cs).unwrap();
}

/// Ceiling estimate for multiple trained transforms: Lloyd iterations
/// (assign each block to the transform with the smallest coefficient L1
/// norm, refit each transform as its cluster's KLT). Reports the mean
/// log2 L1 per block relative to the DCT (a Laplacian rate proxy, in bits
/// per coefficient) and the index cost.
fn kmeans_report(samples: &[[f32; 64]]) {
    let dct = Klt::from_dct(&dct8());
    let l1 = |t: &Klt, x: &[f32; 64]| -> f32 { t.forward(x).iter().map(|v| v.abs()).sum::<f32>() + 1e-3 };
    // Only blocks with real energy matter for rate.
    let xs: Vec<&[f32; 64]> = samples.iter().filter(|x| x.iter().map(|v| v * v).sum::<f32>() > 64.0 * 4.0).collect();
    let base: f64 = xs.iter().map(|x| (l1(&dct, x) as f64).log2()).sum::<f64>() / xs.len() as f64;
    eprintln!("kmeans: {} blocks with energy (of {})", xs.len(), samples.len());
    for k in [1usize, 2, 4, 8, 16] {
        // Initialise: DCT, then KLTs of energy-sorted chunks.
        let mut sets: Vec<Klt> = vec![dct.clone(); k];
        let mut assign: Vec<usize> = (0..xs.len()).map(|i| i % k).collect();
        for it in 0..8 {
            let mut cov = Cov::new(k);
            for (x, &a) in xs.iter().zip(&assign) {
                cov.add(a, x);
            }
            for j in 0..k {
                if cov.n[j] > 1000.0 {
                    sets[j] = Klt::from_cov(cov.matrix(j));
                }
            }
            let mut tot = 0.0;
            for (i, x) in xs.iter().enumerate() {
                let (b, v) = (0..k).map(|j| (j, l1(&sets[j], x))).min_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
                assign[i] = b;
                tot += (v as f64).log2();
            }
            let gain = (base - tot / xs.len() as f64) * 64.0;
            if it == 7 || it == 0 {
                eprintln!("  K={k} iter {it}: L1-rate proxy saves {gain:.2} bits per 8x8 block vs DCT; index costs {:.2}", (k as f64).log2());
            }
        }
    }
}

fn load_cov(path: &str) -> Vec<Vec<f64>> {
    std::fs::read_to_string(path).unwrap().lines().map(|l| l.split_whitespace().map(|x| x.parse().unwrap()).collect()).collect()
}

const KLT_SETS: usize = 2;

fn load(path: &str, max_frames: usize) -> Vec<Frame> {
    let mut rd = Y4mReader::new(BufReader::new(File::open(path).unwrap())).unwrap();
    let mut frames = Vec::new();
    while frames.len() < max_frames
        && let Some(b) = rd.next_frame().unwrap()
    {
        frames.push(Frame::from_i420(rd.width, rd.height, &b));
    }
    frames
}

const CLASSES: usize = 8;
const COMPS: usize = 3 * CLASSES * 64;
const LMAX: i64 = 255;
const WIDTH: usize = 2 * LMAX as usize + 1;
const BG_WINDOW: usize = 15;
const DEADZONE: f32 = 1.0 / 3.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Pred {
    Zero,
    Int,
    Qpel,
    Global,
    Bg,
    All,
    Avg,
    Extrap,
    Dct3d,
    Series,
    Back,
    Lsq,
    Oracle,
    OracleMs,
    Blk8,
    Blk4,
    /// Motion field: smoothness weight in 1/100, node spacing.
    Dense(u32, usize),
    /// Wavelet-coded motion field: step in 1/100 pixel, smoothness in 1/100,
    /// node spacing, temporal prediction.
    Wav(u32, u32, usize, bool),
    /// Node-coded motion field (mesh): node spacing, smoothness in 1/100.
    Mesh(usize, u32),
    /// Motion-vector predictor candidates: 1 = col, 2 = proj, 4 = tm.
    Mvp(u8),
}

impl Pred {
    fn parse(s: &str) -> Pred {
        let hund = |x: &str| (x.parse::<f32>().unwrap() * 100.0).round() as u32;
        match s {
            "zero" => Pred::Zero,
            "int" => Pred::Int,
            "qpel" => Pred::Qpel,
            "global" => Pred::Global,
            "bg" => Pred::Bg,
            "all" => Pred::All,
            "avg" => Pred::Avg,
            "extrap" => Pred::Extrap,
            "dct3d" => Pred::Dct3d,
            "series" => Pred::Series,
            "back" => Pred::Back,
            "lsq" => Pred::Lsq,
            "oracle" => Pred::Oracle,
            "oracle_ms" => Pred::OracleMs,
            "blk8" => Pred::Blk8,
            "blk4" => Pred::Blk4,
            _ if s.starts_with("dense:") => {
                let v: Vec<&str> = s[6..].split(':').collect();
                Pred::Dense(hund(v[0]), v.get(1).map_or(4, |g| g.parse().unwrap()))
            }
            _ if s.starts_with("mvp:") => Pred::Mvp(s[4..].split('+').fold(0, |m, c| {
                m | match c {
                    "col" => 1,
                    "proj" => 2,
                    "tm" => 4,
                    "none" => 0,
                    _ => panic!("unknown mvp candidate {c}"),
                }
            })),
            _ if s.starts_with("mesh:") => {
                let v: Vec<&str> = s[5..].split(':').collect();
                Pred::Mesh(v[0].parse().unwrap(), v.get(1).map_or(0, |r| hund(r)))
            }
            _ if s.starts_with("wav:") => {
                let v: Vec<&str> = s[4..].split(':').collect();
                Pred::Wav(hund(v[0]), hund(v[1]), v.get(2).map_or(4, |g| g.parse().unwrap()), v.get(3) == Some(&"1"))
            }
            _ => panic!("unknown predictor {s}"),
        }
    }
    fn name(self) -> String {
        match self {
            Pred::Wav(st, r, g, t) => {
                return format!("wav:{}:{}:{g}:{}", st as f32 / 100.0, r as f32 / 100.0, t as u8);
            }
            Pred::Dense(r, g) => return format!("dense:{}:{g}", r as f32 / 100.0),
            Pred::Mesh(g, r) => return format!("mesh:{g}:{}", r as f32 / 100.0),
            Pred::Mvp(m) => {
                let v: Vec<&str> = [(1, "col"), (2, "proj"), (4, "tm")].iter().filter(|e| m & e.0 != 0).map(|e| e.1).collect();
                return format!("mvp:{}", if v.is_empty() { "none".to_string() } else { v.join("+") });
            }
            _ => {}
        }
        match self {
            Pred::Zero => "zero",
            Pred::Int => "int",
            Pred::Qpel => "qpel",
            Pred::Global => "global",
            Pred::Bg => "bg",
            Pred::All => "all",
            Pred::Avg => "avg",
            Pred::Extrap => "extrap",
            Pred::Dct3d => "dct3d",
            Pred::Series => "series",
            Pred::Back => "back",
            Pred::Lsq => "lsq",
            Pred::Oracle => "oracle",
            Pred::OracleMs => "oracle_ms",
            Pred::Blk8 => "blk8",
            Pred::Blk4 => "blk4",
            Pred::Dense(..) | Pred::Wav(..) | Pred::Mesh(..) | Pred::Mvp(_) => unreachable!(),
        }
        .to_string()
    }
    fn split(self) -> Option<usize> {
        match self {
            Pred::Blk8 => Some(8),
            Pred::Blk4 => Some(4),
            _ => None,
        }
    }
    fn field(self) -> bool {
        matches!(self, Pred::Dense(..) | Pred::Wav(..) | Pred::Mesh(..))
    }
    fn subpel(self) -> bool {
        !matches!(self, Pred::Zero | Pred::Int)
    }
    fn global(self) -> bool {
        matches!(self, Pred::Global | Pred::All)
    }
    fn bg(self) -> bool {
        matches!(self, Pred::Bg | Pred::All)
    }
    /// Fixed-weight series modes this predictor set may use.
    fn fixed_modes(self) -> &'static [Mode] {
        match self {
            Pred::Avg => &[Mode::Avg],
            Pred::Extrap => &[Mode::Extrap],
            Pred::Dct3d => &[Mode::Dct3d],
            Pred::Series => &[Mode::Avg, Mode::Extrap, Mode::Dct3d],
            _ => &[],
        }
    }
    fn series(self) -> bool {
        matches!(self, Pred::Avg | Pred::Extrap | Pred::Dct3d | Pred::Series | Pred::Back | Pred::Lsq | Pred::Oracle | Pred::OracleMs)
    }
}

/// Causal temporal-DCT weights: for the window [x0, x1, .., x(n-1)] (x0 the
/// new sample), the x0 that minimises the energy of the orthonormal DCT-II
/// coefficients k >= keep, as weights on x1..x(n-1).
fn dct_extrap_weights(n: usize, keep: usize) -> [f32; 3] {
    let g = |k: usize, i: usize| {
        let a = if k == 0 { (1.0 / n as f64).sqrt() } else { (2.0 / n as f64).sqrt() };
        a * (std::f64::consts::PI * (2 * i + 1) as f64 * k as f64 / (2 * n) as f64).cos()
    };
    let den: f64 = (keep..n).map(|k| g(k, 0).powi(2)).sum();
    let mut w = [0f32; 3];
    for i in 1..n {
        w[i - 1] = (-(keep..n).map(|k| g(k, 0) * g(k, i)).sum::<f64>() / den) as f32;
    }
    w
}

/// Solve the 3x3 system `a w = b` (Gaussian elimination, partial pivoting).
fn solve3(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let mut m: [[f64; 4]; 3] = std::array::from_fn(|i| [a[i][0], a[i][1], a[i][2], b[i]]);
    for i in 0..3 {
        let p = (i..3).max_by(|&x, &y| m[x][i].abs().total_cmp(&m[y][i].abs()))?;
        m.swap(i, p);
        if m[i][i].abs() < 1e-9 {
            return None;
        }
        for r in 0..3 {
            if r != i {
                let f = m[r][i] / m[i][i];
                for c in 0..4 {
                    m[r][c] -= f * m[i][c];
                }
            }
        }
    }
    Some([m[0][3] / m[0][0], m[1][3] / m[1][1], m[2][3] / m[2][2]])
}

/// Ridge least squares: weights w minimising |y - X w|^2 + rho |w - copy|^2,
/// copy = (1, 0, 0), over samples (x, y). `rho` is relative to the mean
/// diagonal of X'X.
fn lsq3(xs: &[[f32; 3]], ys: &[f32], rho: f64) -> [f32; 3] {
    let (mut a, mut b) = ([[0f64; 3]; 3], [0f64; 3]);
    for (x, &y) in xs.iter().zip(ys) {
        for i in 0..3 {
            for j in 0..3 {
                a[i][j] += x[i] as f64 * x[j] as f64;
            }
            b[i] += x[i] as f64 * y as f64;
        }
    }
    let r = rho * (a[0][0] + a[1][1] + a[2][2]) / 3.0 + 1e-6;
    for i in 0..3 {
        a[i][i] += r;
    }
    b[0] += r;
    match solve3(a, b) {
        Some(w) => [w[0] as f32, w[1] as f32, w[2] as f32],
        None => [1.0, 0.0, 0.0],
    }
}

/// Bilinear sample with edge clamping.
#[inline]
fn sample(p: &Plane, x: f32, y: f32) -> f32 {
    let x = x.clamp(0.0, (p.width - 1) as f32);
    let y = y.clamp(0.0, (p.height - 1) as f32);
    let (x0, y0) = (x.floor() as usize, y.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(p.width - 1), (y0 + 1).min(p.height - 1));
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let a = p.at(x0, y0) as f32 * (1.0 - fx) + p.at(x1, y0) as f32 * fx;
    let b = p.at(x0, y1) as f32 * (1.0 - fx) + p.at(x1, y1) as f32 * fx;
    a * (1.0 - fy) + b * fy
}

/// Affine motion: (x, y) -> (a0 + a1 x + a2 y, b0 + b1 x + b2 y), luma pixels.
#[derive(Clone, Copy)]
struct Affine([f32; 6]);

impl Affine {
    fn identity() -> Self {
        Affine([0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    }
    fn map(&self, x: f32, y: f32) -> (f32, f32) {
        let a = &self.0;
        (a[0] + a[1] * x + a[2] * y, a[3] + a[4] * x + a[5] * y)
    }
    /// Chroma plane mapping: same linear part, half the translation.
    fn map_chroma(&self, x: f32, y: f32) -> (f32, f32) {
        let a = &self.0;
        (a[0] / 2.0 + a[1] * x + a[2] * y, a[3] / 2.0 + a[4] * x + a[5] * y)
    }
}

/// Least-squares affine fit of (src -> dst) point pairs, two rounds with
/// outlier rejection (> 2 px). Identity if under-determined.
type Match = ((f32, f32), (f32, f32));
/// (plane, x, y, prediction, source) of one 8x8 block.
type Block = (usize, usize, usize, [f32; 64], [f32; 64]);

fn fit_affine(pts: &[Match]) -> Affine {
    let solve3 = |m: [[f64; 4]; 3]| -> Option<[f64; 3]> {
        let mut m = m;
        for i in 0..3 {
            let p = (i..3).max_by(|&a, &b| m[a][i].abs().total_cmp(&m[b][i].abs()))?;
            m.swap(i, p);
            if m[i][i].abs() < 1e-9 {
                return None;
            }
            for r in 0..3 {
                if r != i {
                    let f = m[r][i] / m[i][i];
                    for c in 0..4 {
                        m[r][c] -= f * m[i][c];
                    }
                }
            }
        }
        Some([m[0][3] / m[0][0], m[1][3] / m[1][1], m[2][3] / m[2][2]])
    };
    let mut use_pts: Vec<_> = pts.to_vec();
    let mut model = Affine::identity();
    for _ in 0..2 {
        if use_pts.len() < 6 {
            return model;
        }
        let mut ata = [[0f64; 3]; 3];
        let (mut atx, mut aty) = ([0f64; 3], [0f64; 3]);
        for &((x, y), (u, v)) in &use_pts {
            let r = [1.0, x as f64, y as f64];
            for i in 0..3 {
                for j in 0..3 {
                    ata[i][j] += r[i] * r[j];
                }
                atx[i] += r[i] * u as f64;
                aty[i] += r[i] * v as f64;
            }
        }
        let aug = |b: [f64; 3]| -> [[f64; 4]; 3] {
            std::array::from_fn(|i| [ata[i][0], ata[i][1], ata[i][2], b[i]])
        };
        let (Some(px), Some(py)) = (solve3(aug(atx)), solve3(aug(aty))) else { return model };
        model = Affine([px[0] as f32, px[1] as f32, px[2] as f32, py[0] as f32, py[1] as f32, py[2] as f32]);
        use_pts.retain(|&((x, y), (u, v))| {
            let (mu, mv) = model.map(x, y);
            (mu - u).abs() <= 2.0 && (mv - v).abs() <= 2.0
        });
    }
    model
}

fn dct8() -> [[f32; 8]; 8] {
    std::array::from_fn(|k| {
        let a = if k == 0 { (1.0f64 / 8.0).sqrt() } else { (2.0f64 / 8.0).sqrt() };
        std::array::from_fn(|n| (a * ((2 * n + 1) as f64 * k as f64 * std::f64::consts::PI / 16.0).cos()) as f32)
    })
}

fn fdct(c: &[[f32; 8]; 8], x: &[f32; 64]) -> [f32; 64] {
    let mut t = [0.0f32; 64];
    for k in 0..8 {
        for j in 0..8 {
            t[k * 8 + j] = (0..8).map(|i| c[k][i] * x[i * 8 + j]).sum();
        }
    }
    std::array::from_fn(|i| (0..8).map(|j| t[(i / 8) * 8 + j] * c[i % 8][j]).sum())
}

fn idct(c: &[[f32; 8]; 8], y: &[f32; 64]) -> [f32; 64] {
    let mut t = [0.0f32; 64];
    for i in 0..8 {
        for l in 0..8 {
            t[i * 8 + l] = (0..8).map(|k| c[k][i] * y[k * 8 + l]).sum();
        }
    }
    std::array::from_fn(|p| (0..8).map(|l| t[(p / 8) * 8 + l] * c[l][p % 8]).sum())
}

fn entropy_bits(counts: impl Iterator<Item = u64> + Clone) -> f64 {
    let total: u64 = counts.clone().sum();
    if total == 0 {
        return 0.0;
    }
    counts.filter(|&c| c > 0).map(|c| -(c as f64) * (c as f64 / total as f64).log2()).sum()
}

/// Rough bits for a signed integer (Exp-Golomb-like), for mode decisions only.
fn est_bits(v: i32) -> f32 {
    2.0 * ((v.unsigned_abs() + 1) as f32).log2().floor() + 1.0
}

/// Gaussian reverse water-filling rate (bits) for total SSE `dist`.
fn waterfill(comps: &[(f64, f64)], dist: f64) -> f64 {
    let eval = |theta: f64| {
        let (mut r, mut d) = (0.0, 0.0);
        for &(n, var) in comps {
            if theta < var {
                r += n * 0.5 * (var / theta).log2();
                d += n * theta;
            } else {
                d += n * var;
            }
        }
        (r, d)
    };
    let (mut lo, mut hi) = (1e-9f64, 1e9f64);
    for _ in 0..200 {
        let mid = (lo * hi).sqrt();
        if eval(mid).1 > dist { hi = mid } else { lo = mid }
    }
    eval(lo).0
}

/// Per-pixel median of a set of planes.
fn median_plane(planes: &[&Plane]) -> Plane {
    let mut out = planes[0].clone();
    let mut v = Vec::with_capacity(planes.len());
    for i in 0..out.data.len() {
        v.clear();
        v.extend(planes.iter().map(|p| p.data[i]));
        v.sort_unstable();
        out.data[i] = v[v.len() / 2];
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Mode {
    Mv,
    Global,
    Bg,
    Avg,
    Extrap,
    Dct3d,
    Back,
    Lsq,
    Split,
    Warp,
}

impl Mode {
    fn uses_mv(self) -> bool {
        !matches!(self, Mode::Global | Mode::Bg | Mode::Warp)
    }
}

/// Motion field sampled at nodes every `g` luma pixels (frame corners
/// included), in luma pixels; bilinear in between.
#[derive(Clone)]
struct Field {
    g: usize,
    gw: usize,
    gh: usize,
    u: Vec<f32>,
    v: Vec<f32>,
}

impl Field {
    #[inline]
    fn at(&self, x: f32, y: f32) -> (f32, f32) {
        let gx = (x / self.g as f32).clamp(0.0, (self.gw - 1) as f32);
        let gy = (y / self.g as f32).clamp(0.0, (self.gh - 1) as f32);
        let (x0, y0) = (gx.floor() as usize, gy.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(self.gw - 1), (y0 + 1).min(self.gh - 1));
        let (fx, fy) = (gx - x0 as f32, gy - y0 as f32);
        let bl = |c: &Vec<f32>| {
            let a = c[y0 * self.gw + x0] * (1.0 - fx) + c[y0 * self.gw + x1] * fx;
            let b = c[y1 * self.gw + x0] * (1.0 - fx) + c[y1 * self.gw + x1] * fx;
            a * (1.0 - fy) + b * fy
        };
        (bl(&self.u), bl(&self.v))
    }
}

/// Fit a motion field to `cur` from `refp`: nodes start at their macroblock's
/// integer vector, then coordinate descent on the warped SAD of each node's
/// support (steps 1, 1/2, 1/4 pixel), plus `smooth` per pixel of deviation
/// from the mean of the 4-neighbour nodes.
#[allow(clippy::too_many_arguments)]
fn estimate_field(
    cur: &Plane,
    refp: &Plane,
    int_mv: &[(i32, i32)],
    mbw: usize,
    mbh: usize,
    smooth: f32,
    grid: usize,
    init: Option<&Field>,
) -> Field {
    let (w, h) = (cur.width, cur.height);
    #[allow(non_snake_case)]
    let GRID = grid;
    let (gw, gh) = (w.div_ceil(GRID) + 1, h.div_ceil(GRID) + 1);
    let mut f = Field { g: GRID, gw, gh, u: vec![0.0; gw * gh], v: vec![0.0; gw * gh] };
    for j in 0..gh {
        for i in 0..gw {
            let m = int_mv[((j * GRID / 16).min(mbh - 1)) * mbw + (i * GRID / 16).min(mbw - 1)];
            f.u[j * gw + i] = m.0 as f32 / 4.0;
            f.v[j * gw + i] = m.1 as f32 / 4.0;
        }
    }
    // Start from the previous field where that fits better.
    if let Some(p) = init {
        let g = GRID as isize;
        for j in 0..gh {
            for i in 0..gw {
                let k = j * gw + i;
                let (cx, cy) = ((i * GRID) as isize, (j * GRID) as isize);
                let sad = |u: f32, v: f32| -> f32 {
                    let mut s = 0.0;
                    for y in (cy - g + 1).max(0)..(cy + g).min(h as isize) {
                        for x in (cx - g + 1).max(0)..(cx + g).min(w as isize) {
                            s += (cur.at(x as usize, y as usize) as f32 - sample(refp, x as f32 + u, y as f32 + v)).abs();
                        }
                    }
                    s
                };
                if sad(p.u[k], p.v[k]) < sad(f.u[k], f.v[k]) {
                    f.u[k] = p.u[k];
                    f.v[k] = p.v[k];
                }
            }
        }
    }
    let g = GRID as isize;
    let cost = |f: &Field, i: usize, j: usize| -> f32 {
        let (cx, cy) = ((i * GRID) as isize, (j * GRID) as isize);
        let mut s = 0.0;
        for y in (cy - g + 1).max(0)..(cy + g).min(h as isize) {
            for x in (cx - g + 1).max(0)..(cx + g).min(w as isize) {
                let (du, dv) = f.at(x as f32, y as f32);
                s += (cur.at(x as usize, y as usize) as f32 - sample(refp, x as f32 + du, y as f32 + dv)).abs();
            }
        }
        s
    };
    for step in [1.0f32, 0.5, 0.25] {
        for j in 0..gh {
            for i in 0..gw {
                let k = j * gw + i;
                let (u0, v0) = (f.u[k], f.v[k]);
                let nb: Vec<usize> = [(i > 0, k.wrapping_sub(1)), (i + 1 < gw, k + 1), (j > 0, k.wrapping_sub(gw)), (j + 1 < gh, k + gw)]
                    .iter()
                    .filter(|e| e.0)
                    .map(|e| e.1)
                    .collect();
                let mu = nb.iter().map(|&n| f.u[n]).sum::<f32>() / nb.len() as f32;
                let mv_ = nb.iter().map(|&n| f.v[n]).sum::<f32>() / nb.len() as f32;
                let cost = |f: &Field| cost(f, i, j) + smooth * ((f.u[k] - mu).abs() + (f.v[k] - mv_).abs());
                let mut best = (cost(&f), u0, v0);
                for (dx, dy) in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)] {
                    f.u[k] = u0 + dx * step;
                    f.v[k] = v0 + dy * step;
                    let c = cost(&f);
                    if c < best.0 {
                        best = (c, f.u[k], f.v[k]);
                    }
                }
                f.u[k] = best.1;
                f.v[k] = best.2;
            }
        }
    }
    f
}

/// One level of the 5/3 lifting wavelet on `x` (any length >= 2), symmetric
/// extension; output low band first.
fn lift53(x: &mut [f32], inverse: bool) {
    let n = x.len();
    if n < 2 {
        return;
    }
    let at = |x: &[f32], i: isize| x[if i < 0 { (-i) as usize } else if i as usize >= n { 2 * (n - 1) - i as usize } else { i as usize }];
    if !inverse {
        for i in (1..n).step_by(2) {
            x[i] -= 0.5 * (at(x, i as isize - 1) + at(x, i as isize + 1));
        }
        for i in (0..n).step_by(2) {
            x[i] += 0.25 * (at(x, i as isize - 1) + at(x, i as isize + 1));
        }
        let t: Vec<f32> = (0..n).step_by(2).chain((1..n).step_by(2)).map(|i| x[i]).collect();
        x.copy_from_slice(&t);
    } else {
        let nl = n.div_ceil(2);
        let mut t = vec![0.0; n];
        for i in 0..n {
            t[i] = if i % 2 == 0 { x[i / 2] } else { x[nl + i / 2] };
        }
        x.copy_from_slice(&t);
        for i in (0..n).step_by(2) {
            x[i] -= 0.25 * (at(x, i as isize - 1) + at(x, i as isize + 1));
        }
        for i in (1..n).step_by(2) {
            x[i] += 0.5 * (at(x, i as isize - 1) + at(x, i as isize + 1));
        }
    }
}

/// Multi-level separable 2D 5/3 wavelet of a `w` x `h` array, in place.
fn dwt2(d: &mut [f32], w: usize, h: usize, levels: usize, inverse: bool) {
    let mut sizes = vec![(w, h)];
    for _ in 1..levels {
        let (a, b) = *sizes.last().unwrap();
        sizes.push((a.div_ceil(2), b.div_ceil(2)));
    }
    let one = |d: &mut [f32], (lw, lh): (usize, usize), inverse: bool| {
        let rows = |d: &mut [f32]| {
            for y in 0..lh {
                let mut r: Vec<f32> = d[y * w..y * w + lw].to_vec();
                lift53(&mut r, inverse);
                d[y * w..y * w + lw].copy_from_slice(&r);
            }
        };
        let cols = |d: &mut [f32]| {
            for x in 0..lw {
                let mut c: Vec<f32> = (0..lh).map(|y| d[y * w + x]).collect();
                lift53(&mut c, inverse);
                for y in 0..lh {
                    d[y * w + x] = c[y];
                }
            }
        };
        if inverse {
            cols(d);
            rows(d);
        } else {
            rows(d);
            cols(d);
        }
    };
    if inverse {
        for &s in sizes.iter().rev() {
            one(d, s, true);
        }
    } else {
        for &s in &sizes {
            one(d, s, false);
        }
    }
}

/// Subband id of coefficient (x, y) after `levels` levels on a `w` x `h` array.
fn subband(x: usize, y: usize, w: usize, h: usize, levels: usize) -> u8 {
    let (mut lw, mut lh) = (w, h);
    for l in 0..levels {
        let (nw, nh) = (lw.div_ceil(2), lh.div_ceil(2));
        if x >= nw || y >= nh {
            return (l * 4 + (x >= nw) as usize + 2 * (y >= nh) as usize) as u8;
        }
        (lw, lh) = (nw, nh);
    }
    (levels * 4) as u8
}

const WAV_LEVELS: usize = 3;

/// Decoder-side motion estimate for the macroblock at (bx, by): the vector
/// (quarter-pel) whose reference best matches the already-decoded 4-pixel
/// strip above and left of the block. Integer search +-8 around `guess`,
/// then half and quarter-pel refinement. `guess` if there is no template.
fn template_mv(rec: &Plane, refp: &Plane, bx: usize, by: usize, guess: (i32, i32)) -> (i32, i32) {
    let mut px: Vec<(usize, usize)> = Vec::new();
    if by >= 4 {
        for y in by - 4..by {
            for x in bx.saturating_sub(4)..(bx + 16).min(rec.width) {
                px.push((x, y));
            }
        }
    }
    if bx >= 4 {
        for y in by..by + 16 {
            for x in bx - 4..bx {
                px.push((x, y));
            }
        }
    }
    if px.is_empty() {
        return guess;
    }
    let (w, h) = (refp.width as i32, refp.height as i32);
    let int_cost = |dx: i32, dy: i32| -> u32 {
        px.iter()
            .map(|&(x, y)| {
                let rx = (x as i32 + dx).clamp(0, w - 1) as usize;
                let ry = (y as i32 + dy).clamp(0, h - 1) as usize;
                (rec.at(x, y) as i32 - refp.at(rx, ry) as i32).unsigned_abs()
            })
            .sum()
    };
    let (gx, gy) = ((guess.0 as f32 / 4.0).round() as i32, (guess.1 as f32 / 4.0).round() as i32);
    let mut best = (u32::MAX, gx, gy);
    for dy in gy - 8..=gy + 8 {
        for dx in gx - 8..=gx + 8 {
            let c = int_cost(dx, dy);
            if c < best.0 || (c == best.0 && (dx - gx).abs() + (dy - gy).abs() < (best.1 - gx).abs() + (best.2 - gy).abs()) {
                best = (c, dx, dy);
            }
        }
    }
    let f_cost = |m: (i32, i32)| -> f32 {
        px.iter()
            .map(|&(x, y)| (rec.at(x, y) as f32 - sample(refp, x as f32 + m.0 as f32 / 4.0, y as f32 + m.1 as f32 / 4.0)).abs())
            .sum()
    };
    let mut mv = (best.1 * 4, best.2 * 4);
    let mut bc = f_cost(mv);
    for step in [2, 1] {
        let c0 = mv;
        for dy in -1..=1 {
            for dx in -1..=1 {
                let m = (c0.0 + dx * step, c0.1 + dy * step);
                let c = f_cost(m);
                if c < bc {
                    (bc, mv) = (c, m);
                }
            }
        }
    }
    mv
}

struct Run {
    hist: Vec<u32>,
    escape_bits: f64,
    n: Vec<u64>,
    sumsq: Vec<f64>,
    sse: [f64; 3],
    pixels: [u64; 3],
    class_counts: [u64; CLASSES],
    /// Coded-block flags per (plane, class): [uncoded, coded].
    cbf: [[[u64; 2]; CLASSES]; 3],
    mode_counts: HashMap<Mode, u64>,
    mvd_counts: HashMap<(i32, i32), u64>,
    global_bits: f64,
    /// Sent least-squares weights: (tap, weight in 1/32 minus copy).
    wq_counts: HashMap<(usize, i32), u64>,
    /// Wavelet motion-field levels: (subband, level) counts.
    field_counts: HashMap<(u8, i32), u64>,
    /// Mesh node vector differences (quarter-pel).
    node_counts: HashMap<(i32, i32), u64>,
    /// Index of the motion-vector predictor used, when there is a choice.
    mvp_idx: [u64; 4],
    /// Encoder seconds.
    secs: f64,
    /// Residual covariances (training only).
    cov: Cov,
    /// Every 8th luma residual block (training only).
    samples: Vec<[f32; 64]>,
    gap: gap::Gap,
    /// Integer search positions evaluated (16x16 SADs).
    me_pos: u64,
    /// Receiver-side search positions (search modes rx, rxr).
    rx_pos: u64,
    /// 16x16 luma predictions built (sub-pel interpolation + SAD).
    pred_evals: std::cell::Cell<u64>,
    /// 8x8 transforms (forward + inverse).
    xforms: u64,
}

fn encode(frames: &[Frame], pred: Pred, q: f32, opts: Opts) -> Run {
    let use_filter = opts.aif || opts.online;
    let prior = if opts.aif { Interp::load(&aif_path()) } else { Interp::bilinear() };
    let mut filt = prior.clone();
    let mut ostats = Stats::new();
    let use_klt = opts.klt || opts.kltonline;
    let prior_tr: Vec<Klt> = if opts.klt { Klt::load(&klt_path()) } else { vec![Klt::from_dct(&dct8()); KLT_SETS] };
    let prior_cov: Option<Vec<Vec<f64>>> = if opts.klt && opts.kltonline { Some(load_cov(&(klt_path() + ".cov"))) } else { None };
    let mut tr = prior_tr.clone();
    let mut ocov = Cov::new(KLT_SETS);
    let sad = sad16x16_for(features().best());
    let c = dct8();
    let mut run = Run {
        hist: vec![0; COMPS * WIDTH],
        escape_bits: 0.0,
        n: vec![0; COMPS],
        sumsq: vec![0.0; COMPS],
        sse: [0.0; 3],
        pixels: [0; 3],
        class_counts: [0; CLASSES],
        cbf: [[[0; 2]; CLASSES]; 3],
        mode_counts: HashMap::new(),
        mvd_counts: HashMap::new(),
        global_bits: 0.0,
        wq_counts: HashMap::new(),
        field_counts: HashMap::new(),
        node_counts: HashMap::new(),
        mvp_idx: [0; 4],
        secs: 0.0,
        cov: Cov::new(KLT_SETS),
        samples: Vec::new(),
        gap: gap::Gap::new(frames[0].y.width, frames[0].y.height, COMPS),
        me_pos: 0,
        rx_pos: 0,
        pred_evals: std::cell::Cell::new(0),
        xforms: 0,
    };
    let t0 = std::time::Instant::now();
    let lambda = q;
    let w_dct3d = dct_extrap_weights(4, 2);
    let mut recon: Vec<Frame> = vec![frames[0].clone()];
    // Motion field of each coded frame (towards its previous frame), quarter-pel.
    let mut mv_fields: Vec<Vec<(i32, i32)>> = vec![Vec::new()];
    let mut prev_field: Option<Field> = None;
    for t in 1..frames.len() {
        let cur = &frames[t];
        let refr = &recon[t - 1];
        run.gap.begin_frame(cur);
        let (w, h) = (cur.y.width, cur.y.height);
        let (mbw, mbh) = (w / 16, h / 16);

        // Integer motion search for every macroblock (also feeds the global fit).
        let mut int_mv = vec![(0i32, 0i32); mbw * mbh];
        let mut int_sad = vec![0u32; mbw * mbh];
        // Receiver-side estimate (search >= 2): full search between the two
        // latest decoded frames, projected one frame forward (constant
        // velocity). Its work is the receiver's, counted apart.
        let rx_mv: Vec<(i32, i32)> = if matches!(opts.search, 2 | 3) && t >= 2 {
            let (a, b) = (&recon[t - 1].y, &recon[t - 2].y);
            let mut field = vec![(0i32, 0i32); mbw * mbh];
            for k in 0..mbw * mbh {
                let (bx, by) = ((k % mbw) * 16, (k / mbw) * 16);
                let o = by * w + bx;
                let mut best = (sad(&a.data[o..], w, &b.data[o..], w), 0i32, 0i32);
                for dy in -16i32..=16 {
                    for dx in -16i32..=16 {
                        let (x, y) = (bx as i32 + dx, by as i32 + dy);
                        if x < 0 || y < 0 || x + 16 > w as i32 || y + 16 > h as i32 {
                            continue;
                        }
                        run.rx_pos += 1;
                        let s = sad(&a.data[o..], w, &b.data[y as usize * w + x as usize..], w);
                        if s < best.0 || (s == best.0 && dx.abs() + dy.abs() < best.1.abs() + best.2.abs()) {
                            best = (s, dx, dy);
                        }
                    }
                }
                field[k] = (best.1 * 4, best.2 * 4);
            }
            let mut proj = field.clone();
            for (k, &m) in field.iter().enumerate() {
                let cx = ((k % mbw) * 16 + 8) as f32 - m.0 as f32 / 4.0;
                let cy = ((k / mbw) * 16 + 8) as f32 - m.1 as f32 / 4.0;
                if cx >= 0.0 && cy >= 0.0 && cx < (mbw * 16) as f32 && cy < (mbh * 16) as f32 {
                    proj[(cy as usize / 16) * mbw + cx as usize / 16] = m;
                }
            }
            proj
        } else {
            vec![(0, 0); mbw * mbh]
        };
        let prev_mv_field: Vec<(i32, i32)> = if t >= 2 { mv_fields[t - 1].clone() } else { vec![(0, 0); mbw * mbh] };
        for my in 0..mbh {
            for mx in 0..mbw {
                let (bx, by) = (mx * 16, my * 16);
                let o = by * w + bx;
                let zero = sad(&cur.y.data[o..], w, &refr.y.data[o..], w);
                let mut best = (zero, 0i32, 0i32);
                if matches!(opts.search, 2 | 3) {
                    int_mv[my * mbw + mx] = rx_mv[my * mbw + mx];
                    int_sad[my * mbw + mx] = zero;
                    continue;
                }
                if matches!(opts.search, 1 | 4) && pred != Pred::Zero {
                    let k = my * mbw + mx;
                    let mut cands: Vec<(i32, i32)> = Vec::with_capacity(8);
                    let q = |m: (i32, i32)| ((m.0 as f32 / 4.0).round() as i32, (m.1 as f32 / 4.0).round() as i32);
                    if mx > 0 {
                        cands.push(q(int_mv[k - 1]));
                    }
                    if my > 0 {
                        cands.push(q(int_mv[k - mbw]));
                        if mx + 1 < mbw {
                            cands.push(q(int_mv[k - mbw + 1]));
                        }
                    }
                    cands.push(q(prev_mv_field[k]));
                    let mut test = |dx: i32, dy: i32, best: &mut (u32, i32, i32)| {
                        let (x, y) = (bx as i32 + dx, by as i32 + dy);
                        if x < 0 || y < 0 || x + 16 > w as i32 || y + 16 > h as i32 || (dx, dy) == (best.1, best.2) {
                            return;
                        }
                        run.me_pos += 1;
                        let s = sad(&cur.y.data[o..], w, &refr.y.data[y as usize * w + x as usize..], w);
                        if s < best.0 || (s == best.0 && dx.abs() + dy.abs() < best.1.abs() + best.2.abs()) {
                            *best = (s, dx, dy);
                        }
                    };
                    for c in cands {
                        test(c.0, c.1, &mut best);
                    }
                    // Small diamond refinement until it stops improving (at most 4 rounds).
                    for _ in 0..4 {
                        let c = (best.1, best.2);
                        for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                            test(c.0 + dx, c.1 + dy, &mut best);
                        }
                        if (best.1, best.2) == c {
                            break;
                        }
                    }
                    int_mv[k] = (best.1 * 4, best.2 * 4);
                    int_sad[k] = best.0;
                    if opts.search == 4 {
                        // Sub-pel offset per axis from a parabola through the
                        // SADs at -1, 0, +1 (4 extra integer SADs, no interpolation).
                        let mut at = |dx: i32, dy: i32| -> Option<f32> {
                            let (x, y) = (bx as i32 + dx, by as i32 + dy);
                            if x < 0 || y < 0 || x + 16 > w as i32 || y + 16 > h as i32 {
                                return None;
                            }
                            run.me_pos += 1;
                            Some(sad(&cur.y.data[o..], w, &refr.y.data[y as usize * w + x as usize..], w) as f32)
                        };
                        let c = best.0 as f32;
                        let frac = |m: Option<f32>, p: Option<f32>| -> i32 {
                            match (m, p) {
                                (Some(m), Some(p)) if m + p - 2.0 * c > 0.0 => {
                                    (((m - p) / (2.0 * (m + p - 2.0 * c))) * 4.0).round().clamp(-2.0, 2.0) as i32
                                }
                                _ => 0,
                            }
                        };
                        let fx = frac(at(best.1 - 1, best.2), at(best.1 + 1, best.2));
                        let fy = frac(at(best.1, best.2 - 1), at(best.1, best.2 + 1));
                        int_mv[k] = (best.1 * 4 + fx, best.2 * 4 + fy);
                    }
                    continue;
                }
                if pred != Pred::Zero {
                    for dy in -16i32..=16 {
                        for dx in -16i32..=16 {
                            let (x, y) = (bx as i32 + dx, by as i32 + dy);
                            if x < 0 || y < 0 || x + 16 > w as i32 || y + 16 > h as i32 {
                                continue;
                            }
                            run.me_pos += 1;
                            let s = sad(&cur.y.data[o..], w, &refr.y.data[y as usize * w + x as usize..], w);
                            if s < best.0 || (s == best.0 && dx.abs() + dy.abs() < best.1.abs() + best.2.abs()) {
                                best = (s, dx, dy);
                            }
                        }
                    }
                }
                int_mv[my * mbw + mx] = (best.1 * 4, best.2 * 4);
                int_sad[my * mbw + mx] = best.0;
            }
        }
        let affine = if pred.global() {
            run.global_bits += 6.0 * 16.0;
            let pts: Vec<_> = (0..mbw * mbh)
                .map(|i| {
                    let (cx, cy) = (((i % mbw) * 16 + 8) as f32, ((i / mbw) * 16 + 8) as f32);
                    let (mx, my) = int_mv[i];
                    ((cx, cy), (cx + mx as f32 / 4.0, cy + my as f32 / 4.0))
                })
                .collect();
            fit_affine(&pts)
        } else {
            Affine::identity()
        };
        let field = if pred.field() {
            let (smooth, grid, temporal) = match pred {
                Pred::Dense(r, g) => (r as f32 / 100.0 * lambda, g, false),
                Pred::Wav(_, r, g, t) => (r as f32 / 100.0 * lambda, g, t),
                Pred::Mesh(g, r) => (r as f32 / 100.0 * lambda, g, false),
                _ => unreachable!(),
            };
            let prev = if temporal { prev_field.as_ref() } else { None };
            let mut f = estimate_field(&cur.y, &refr.y, &int_mv, mbw, mbh, smooth, grid, prev_field.as_ref());
            if let Pred::Wav(st, ..) = pred {
                let step = st as f32 / 100.0;
                let (gw, gh) = (f.gw, f.gh);
                for (ci, comp) in [&mut f.u, &mut f.v].into_iter().enumerate() {
                    if let Some(p) = prev {
                        let pc = if ci == 0 { &p.u } else { &p.v };
                        comp.iter_mut().zip(pc).for_each(|(c, p)| *c -= p);
                    }
                    dwt2(comp, gw, gh, WAV_LEVELS, false);
                    for (k, c) in comp.iter_mut().enumerate() {
                        let l = (*c / step).round() as i32;
                        let band = subband(k % gw, k / gw, gw, gh, WAV_LEVELS);
                        *run.field_counts.entry((band, l)).or_default() += 1;
                        *c = l as f32 * step;
                    }
                    dwt2(comp, gw, gh, WAV_LEVELS, true);
                    if let Some(p) = prev {
                        let pc = if ci == 0 { &p.u } else { &p.v };
                        comp.iter_mut().zip(pc).for_each(|(c, p)| *c += p);
                    }
                }
            }
            if let Pred::Mesh(..) = pred {
                let q4 = |x: f32| (x * 4.0).round() as i32;
                let gw = f.gw;
                let node = |i: isize, j: isize| -> (i32, i32) {
                    if i < 0 || j < 0 || i >= gw as isize {
                        (0, 0)
                    } else {
                        let k = j as usize * gw + i as usize;
                        (q4(f.u[k]), q4(f.v[k]))
                    }
                };
                let med = |p: i32, q2: i32, r: i32| p.max(q2).min(p.min(q2).max(r));
                for j in 0..f.gh as isize {
                    for i in 0..gw as isize {
                        let (a, b, c) = (node(i - 1, j), node(i, j - 1), node(i + 1, j - 1));
                        let n = node(i, j);
                        *run.node_counts.entry((n.0 - med(a.0, b.0, c.0), n.1 - med(a.1, b.1, c.1))).or_default() += 1;
                    }
                }
            }
            prev_field = Some(f.clone());
            Some(f)
        } else {
            None
        };
        let bg = if pred.bg() {
            let lo = t.saturating_sub(BG_WINDOW);
            let hist: Vec<&Frame> = recon[lo..t].iter().collect();
            Some((
                median_plane(&hist.iter().map(|f| &f.y).collect::<Vec<_>>()),
                median_plane(&hist.iter().map(|f| &f.u).collect::<Vec<_>>()),
                median_plane(&hist.iter().map(|f| &f.v).collect::<Vec<_>>()),
            ))
        } else {
            None
        };

        let mut rec = cur.clone();
        let mut mvs = vec![(0i32, 0i32); mbw * mbh];
        let mut mv_mode = vec![false; mbw * mbh];
        // Previous frame's vectors: co-located, and moved forward one frame.
        let prev_mvs: Vec<(i32, i32)> = if t >= 2 { mv_fields[t - 1].clone() } else { vec![(0, 0); mbw * mbh] };
        let mut proj = prev_mvs.clone();
        for (k, &m) in prev_mvs.iter().enumerate() {
            let cx = ((k % mbw) * 16 + 8) as f32 - m.0 as f32 / 4.0;
            let cy = ((k / mbw) * 16 + 8) as f32 - m.1 as f32 / 4.0;
            if cx >= 0.0 && cy >= 0.0 && cx < (mbw * 16) as f32 && cy < (mbh * 16) as f32 {
                proj[(cy as usize / 16) * mbw + cx as usize / 16] = m;
            }
        }
        for my in 0..mbh {
            for mx in 0..mbw {
                let (bx, by) = (mx * 16, my * 16);
                let src_y: [f32; 256] = std::array::from_fn(|i| cur.y.at(bx + i % 16, by + i / 16) as f32);
                let pred_evals = &run.pred_evals;
                let mv_pred_luma = |mv: (i32, i32)| -> [f32; 256] {
                    pred_evals.set(pred_evals.get() + 1);
                    std::array::from_fn(|i| {
                        if use_filter {
                            filt.px(&refr.y, bx + i % 16, by + i / 16, mv)
                        } else {
                            sample(&refr.y, (bx + i % 16) as f32 + mv.0 as f32 / 4.0, (by + i / 16) as f32 + mv.1 as f32 / 4.0)
                        }
                    })
                };
                let sad_f = |p: &[f32; 256]| -> f32 { p.iter().zip(&src_y).map(|(a, b)| (a - b).abs()).sum() };

                // Median motion-vector predictor (left, top, top-right).
                let get = |x: isize, y: isize| -> (i32, i32) {
                    if x < 0 || y < 0 || x >= mbw as isize { (0, 0) } else { mvs[y as usize * mbw + x as usize] }
                };
                let (a, b, cc) = (get(mx as isize - 1, my as isize), get(mx as isize, my as isize - 1), get(mx as isize + 1, my as isize - 1));
                let med = |p: i32, q2: i32, r: i32| p.max(q2).min(p.min(q2).max(r));
                let spatial = (med(a.0, b.0, cc.0), med(a.1, b.1, cc.1));
                let mut cands = vec![spatial];
                if matches!(opts.search, 2 | 3) {
                    cands.insert(0, rx_mv[my * mbw + mx]);
                }
                if let Pred::Mvp(m) = pred {
                    let k = my * mbw + mx;
                    if m & 1 != 0 {
                        cands.push(prev_mvs[k]);
                    }
                    if m & 2 != 0 {
                        cands.push(proj[k]);
                    }
                    if m & 4 != 0 {
                        cands.push(template_mv(&rec.y, &refr.y, bx, by, spatial));
                    }
                }
                let idx_bits = if cands.len() > 1 { (cands.len() as f32).log2() } else { 0.0 };
                // Cheapest predictor for a vector: (estimated bits, index).
                let mv_bits = |mv: (i32, i32)| -> (f32, usize) {
                    cands
                        .iter()
                        .enumerate()
                        .map(|(i, c)| (est_bits(mv.0 - c.0) + est_bits(mv.1 - c.1), i))
                        .min_by(|a, b| a.0.total_cmp(&b.0))
                        .unwrap()
                };

                // Motion vector candidate (integer, optionally refined).
                let mut mv = int_mv[my * mbw + mx];
                let mv_cost = |mv: (i32, i32), p: &[f32; 256]| sad_f(p) + lambda * (mv_bits(mv).0 + idx_bits);
                let mut best_pred = mv_pred_luma(mv);
                let mut best_cost = mv_cost(mv, &best_pred);
                if matches!(pred, Pred::Mvp(_)) {
                    for &c in &cands {
                        let p = mv_pred_luma(c);
                        let cost = mv_cost(c, &p);
                        if cost < best_cost {
                            (best_cost, best_pred, mv) = (cost, p, c);
                        }
                    }
                }
                if pred.subpel() && !matches!(opts.search, 2 | 4) {
                    for step in [2, 1] {
                        let centre = mv;
                        for dy in -1..=1 {
                            for dx in -1..=1 {
                                if dx == 0 && dy == 0 {
                                    continue;
                                }
                                let cand = (centre.0 + dx * step, centre.1 + dy * step);
                                let p = mv_pred_luma(cand);
                                let cost = mv_cost(cand, &p);
                                if cost < best_cost {
                                    (best_cost, best_pred, mv) = (cost, p, cand);
                                }
                            }
                        }
                    }
                }
                let _ = int_sad[my * mbw + mx];
                let mut mode = Mode::Mv;
                let (_, mvp_i) = mv_bits(mv);
                let mvp = cands[mvp_i];
                if cands.len() > 1 {
                    run.mvp_idx[mvp_i] += 1;
                }

                // Split into smaller blocks, each with its own vector.
                let mut subs: Vec<(i32, i32)> = Vec::new();
                if let Some(n) = pred.split() {
                    let per = 16 / n;
                    let mut total = lambda * (1.0 + est_bits(mv.0 - mvp.0) + est_bits(mv.1 - mvp.1));
                    let mut sp = [0f32; 256];
                    for sb in 0..per * per {
                        let (ox, oy) = ((sb % per) * n, (sb / per) * n);
                        let pix = |m: (i32, i32)| -> Vec<f32> {
                            (0..n * n)
                                .map(|i| {
                                    sample(&refr.y, (bx + ox + i % n) as f32 + m.0 as f32 / 4.0, (by + oy + i / n) as f32 + m.1 as f32 / 4.0)
                                })
                                .collect()
                        };
                        let cost = |m: (i32, i32)| -> f32 {
                            let p = pix(m);
                            (0..n * n).map(|i| (p[i] - src_y[(oy + i / n) * 16 + ox + i % n]).abs()).sum::<f32>()
                                + lambda * (est_bits(m.0 - mv.0) + est_bits(m.1 - mv.1))
                        };
                        let mut best = (cost(mv), mv);
                        for step in [8, 4, 2, 1] {
                            let c0 = best.1;
                            for dy in -1..=1 {
                                for dx in -1..=1 {
                                    let m = (c0.0 + dx * step, c0.1 + dy * step);
                                    let c = cost(m);
                                    if c < best.0 {
                                        best = (c, m);
                                    }
                                }
                            }
                        }
                        total += best.0;
                        let p = pix(best.1);
                        for i in 0..n * n {
                            sp[(oy + i / n) * 16 + ox + i % n] = p[i];
                        }
                        subs.push(best.1);
                    }
                    if total < best_cost {
                        (best_cost, best_pred, mode) = (total, sp, Mode::Split);
                        for m in &subs {
                            *run.mvd_counts.entry((m.0 - mv.0, m.1 - mv.1)).or_default() += 1;
                        }
                    }
                }
                if let Some(f) = &field {
                    best_pred = std::array::from_fn(|i| {
                        let (x, y) = ((bx + i % 16) as f32, (by + i / 16) as f32);
                        let (du, dv) = f.at(x, y);
                        sample(&refr.y, x + du, y + dv)
                    });
                    mode = Mode::Warp;
                }

                // Trajectory: (frame, displacement in luma pixels) for x1..x4.
                let mut traj = [(t - 1, (mv.0 as f32 / 4.0, mv.1 as f32 / 4.0)); 4];
                let mut weights = [1.0f32, 0.0, 0.0];
                if pred.series() {
                    for k in 1..4 {
                        let (f, d) = traj[k - 1];
                        traj[k] = if f == 0 {
                            traj[k - 1]
                        } else {
                            let px = ((bx as f32 + 8.0 + d.0) / 16.0).floor().clamp(0.0, (mbw - 1) as f32) as usize;
                            let py = ((by as f32 + 8.0 + d.1) / 16.0).floor().clamp(0.0, (mbh - 1) as f32) as usize;
                            let m = mv_fields[f][py * mbw + px];
                            (f - 1, (d.0 + m.0 as f32 / 4.0, d.1 + m.1 as f32 / 4.0))
                        };
                    }
                    if pred == Pred::OracleMs {
                        for k in 1..3 {
                            let (f, d0) = traj[k];
                            let cost = |d: (f32, f32)| -> f32 {
                                (0..256)
                                    .map(|i| (sample(&recon[f].y, (bx + i % 16) as f32 + d.0, (by + i / 16) as f32 + d.1) - src_y[i]).abs())
                                    .sum()
                            };
                            let mut best = (cost(d0), d0);
                            for step in [1.0f32, 0.5, 0.25] {
                                let c0 = best.1;
                                for dy in -1..=1 {
                                    for dx in -1..=1 {
                                        let d = (c0.0 + dx as f32 * step, c0.1 + dy as f32 * step);
                                        let c = cost(d);
                                        if c < best.0 {
                                            best = (c, d);
                                        }
                                    }
                                }
                            }
                            traj[k] = (f, best.1);
                        }
                    }
                    let xs: Vec<[f32; 256]> = traj
                        .iter()
                        .map(|&(f, d)| {
                            std::array::from_fn(|i| sample(&recon[f].y, (bx + i % 16) as f32 + d.0, (by + i / 16) as f32 + d.1))
                        })
                        .collect();
                    let combine = |w: [f32; 3]| -> [f32; 256] {
                        std::array::from_fn(|i| w[0] * xs[0][i] + w[1] * xs[1][i] + w[2] * xs[2][i])
                    };
                    let mut cands: Vec<(Mode, [f32; 3], f32)> = Vec::new();
                    for &m in pred.fixed_modes() {
                        let w = match m {
                            Mode::Avg => [0.5, 0.5, 0.0],
                            Mode::Extrap => [2.0, -1.0, 0.0],
                            _ => w_dct3d,
                        };
                        cands.push((m, w, 0.0));
                    }
                    let taps = |a: usize| -> Vec<[f32; 3]> { (0..256).map(|i| [xs[a][i], xs[a + 1][i], xs[a + 2][i]]).collect() };
                    match pred {
                        Pred::Back => cands.push((Mode::Back, lsq3(&taps(1), &xs[0], 0.05), 0.0)),
                        Pred::Lsq | Pred::Oracle | Pred::OracleMs => {
                            let w = lsq3(&taps(0), &src_y, 1e-4);
                            if pred != Pred::Lsq {
                                cands.push((Mode::Lsq, w, 0.0));
                            } else {
                                let wq: [f32; 3] = std::array::from_fn(|k| (w[k] * 32.0).round() / 32.0);
                                let bits: f32 = (0..3).map(|k| est_bits((wq[k] * 32.0) as i32 - if k == 0 { 32 } else { 0 })).sum();
                                cands.push((Mode::Lsq, wq, bits));
                            }
                        }
                        _ => {}
                    }
                    for (m, w, extra) in cands {
                        let p = combine(w);
                        let cost = mv_cost(mv, &p) + lambda * (1.0 + extra);
                        if cost < best_cost {
                            (best_cost, best_pred, mode, weights) = (cost, p, m, w);
                        }
                    }
                    if mode == Mode::Lsq && pred == Pred::Lsq {
                        for k in 0..3 {
                            let v = (weights[k] * 32.0).round() as i32 - if k == 0 { 32 } else { 0 };
                            *run.wq_counts.entry((k, v)).or_default() += 1;
                        }
                    }
                }
                if pred.global() {
                    let p: [f32; 256] = std::array::from_fn(|i| {
                        let (x, y) = affine.map((bx + i % 16) as f32, (by + i / 16) as f32);
                        sample(&refr.y, x, y)
                    });
                    let cost = sad_f(&p) + lambda;
                    if cost < best_cost {
                        (best_cost, best_pred, mode) = (cost, p, Mode::Global);
                    }
                }
                if let Some((bgy, _, _)) = &bg {
                    let p: [f32; 256] = std::array::from_fn(|i| bgy.at(bx + i % 16, by + i / 16) as f32);
                    let cost = sad_f(&p) + lambda;
                    if cost < best_cost {
                        (best_pred, mode) = (p, Mode::Bg);
                    }
                }
                let _ = best_cost;
                mv_mode[my * mbw + mx] = mode == Mode::Mv;
                *run.mode_counts.entry(mode).or_default() += 1;
                match mode {
                    m if m.uses_mv() => {
                        *run.mvd_counts.entry((mv.0 - mvp.0, mv.1 - mvp.1)).or_default() += 1;
                        mvs[my * mbw + mx] = mv;
                    }
                    Mode::Global => {
                        let (x, y) = affine.map(bx as f32 + 8.0, by as f32 + 8.0);
                        mvs[my * mbw + mx] = (((x - bx as f32 - 8.0) * 4.0).round() as i32, ((y - by as f32 - 8.0) * 4.0).round() as i32);
                    }
                    _ => mvs[my * mbw + mx] = (0, 0),
                }

                // Chroma predictions for the chosen mode.
                let (cx0, cy0) = (bx / 2, by / 2);
                let chroma_pred = |plane: usize| -> [f32; 64] {
                    let (rp, bgp) = match plane {
                        1 => (&refr.u, bg.as_ref().map(|b| &b.1)),
                        _ => (&refr.v, bg.as_ref().map(|b| &b.2)),
                    };
                    std::array::from_fn(|i| {
                        let (x, y) = ((cx0 + i % 8) as f32, (cy0 + i / 8) as f32);
                        match mode {
                            Mode::Mv => sample(rp, x + mv.0 as f32 / 8.0, y + mv.1 as f32 / 8.0),
                            Mode::Split => {
                                let n = pred.split().unwrap();
                                let m = subs[((2 * (i / 8)) / n) * (16 / n) + (2 * (i % 8)) / n];
                                sample(rp, x + m.0 as f32 / 8.0, y + m.1 as f32 / 8.0)
                            }
                            Mode::Warp => {
                                let (du, dv) = field.as_ref().unwrap().at(2.0 * x + 0.5, 2.0 * y + 0.5);
                                sample(rp, x + du / 2.0, y + dv / 2.0)
                            }
                            m if m.uses_mv() => (0..3)
                                .map(|k| {
                                    let (f, d) = traj[k];
                                    let pl = if plane == 1 { &recon[f].u } else { &recon[f].v };
                                    weights[k] * sample(pl, x + d.0 / 2.0, y + d.1 / 2.0)
                                })
                                .sum(),
                            Mode::Global => {
                                let (u, v) = affine.map_chroma(x, y);
                                sample(rp, u, v)
                            }
                            _ => bgp.unwrap().at(cx0 + i % 8, cy0 + i / 8) as f32,
                        }
                    })
                };

                // Residual blocks: (plane, x0, y0, prediction, source).
                let mut blocks: Vec<Block> = Vec::with_capacity(6);
                for sub in 0..4 {
                    let (ox, oy) = ((sub & 1) * 8, (sub >> 1) * 8);
                    let p: [f32; 64] = std::array::from_fn(|i| best_pred[(oy + i / 8) * 16 + ox + i % 8]);
                    let s: [f32; 64] = std::array::from_fn(|i| src_y[(oy + i / 8) * 16 + ox + i % 8]);
                    blocks.push((0, bx + ox, by + oy, p, s));
                }
                for plane in 1..3 {
                    let src = if plane == 1 { &cur.u } else { &cur.v };
                    let s: [f32; 64] = std::array::from_fn(|i| src.at(cx0 + i % 8, cy0 + i / 8) as f32);
                    blocks.push((plane, cx0, cy0, chroma_pred(plane), s));
                }
                let coefs: Vec<[f32; 64]> = blocks
                    .iter()
                    .map(|(plane, _, _, p, s)| {
                        let res: [f32; 64] = std::array::from_fn(|i| s[i] - p[i]);
                        if opts.collect {
                            run.cov.add((*plane > 0) as usize, &res);
                            if *plane == 0 && (run.cov.n[0] as u64).is_multiple_of(8) {
                                run.samples.push(res);
                            }
                        }
                        if use_klt { tr[(*plane > 0) as usize].forward(&res) } else { fdct(&c, &res) }
                    })
                    .collect();
                let ms = coefs[..4].iter().flat_map(|b| b.iter()).map(|v| (v * v) as f64).sum::<f64>() / 256.0;
                let class = if ms < 0.25 { 0 } else { ((ms.log2().floor() as i64) + 3).clamp(1, CLASSES as i64 - 1) as usize };
                run.class_counts[class] += 1;
                for ((plane, x0, y0, p, s), co) in blocks.iter().zip(&coefs) {
                    // Deadzone quantizer (rounding offset 1/3, as in our intra codec).
                    let levels: [i64; 64] = std::array::from_fn(|f| {
                        let a = (co[f].abs() / q + DEADZONE) as i64;
                        if co[f] < 0.0 { -a } else { a }
                    });
                    let coded = levels.iter().any(|&l| l != 0);
                    run.cbf[*plane][class][coded as usize] += 1;
                    let mut deq = [0f32; 64];
                    for f in 0..64 {
                        let comp = (plane * CLASSES + class) * 64 + f;
                        run.n[comp] += 1;
                        run.sumsq[comp] += (co[f] * co[f]) as f64;
                        if !coded {
                            continue; // all-zero block: only its flag is coded
                        }
                        let l = levels[f];
                        if l.abs() > LMAX {
                            run.escape_bits += 2.0 * (l.abs() as f64).log2() + 1.0;
                        }
                        run.hist[comp * WIDTH + (l.clamp(-LMAX, LMAX) + LMAX) as usize] += 1;
                        deq[f] = l as f32 * q;
                    }
                    let r = if use_klt { tr[(*plane > 0) as usize].inverse(&deq) } else { idct(&c, &deq) };
                    run.xforms += 2;
                    run.gap.block(*plane, class, *x0, *y0, (plane * CLASSES + class) * 64, &levels, co, &deq);
                    if opts.kltonline && coded {
                        ocov.add((*plane > 0) as usize, &r);
                    }
                    let out: [u8; 64] = std::array::from_fn(|i| (p[i] + r[i]).round().clamp(0.0, 255.0) as u8);
                    for i in 0..64 {
                        run.sse[*plane] += (s[i] as f64 - out[i] as f64).powi(2);
                    }
                    run.pixels[*plane] += 64;
                    let dstp = match plane {
                        0 => &mut rec.y,
                        1 => &mut rec.u,
                        _ => &mut rec.v,
                    };
                    for r in 0..8 {
                        let o = (y0 + r) * dstp.stride + x0;
                        dstp.data[o..o + 8].copy_from_slice(&out[r * 8..r * 8 + 8]);
                    }
                }
            }
        }
        if opts.kltonline {
            // Decoder-side refit of the transforms from decoded residuals.
            ocov.scale(0.95);
            for k in 0..KLT_SETS {
                let mut a = ocov.matrix(k);
                if let Some(pc) = &prior_cov {
                    for i in 0..64 * 64 {
                        a[i] += 200.0 * pc[k][i];
                    }
                } else if ocov.n[k] < 500.0 {
                    continue;
                }
                tr[k] = Klt::from_cov(a);
            }
        }
        if opts.online {
            // Decoder-side refit: new reconstruction against the previous one
            // through the transmitted vectors.
            ostats.scale(online_param("SPRUNG_ONLINE_DECAY", 0.95));
            for k in 0..mbw * mbh {
                let m = mvs[k];
                let ph = ((m.1 & 3) * 4 + (m.0 & 3)) as usize;
                if !mv_mode[k] || ph == 0 {
                    continue;
                }
                let (bx, by) = ((k % mbw) * 16, (k / mbw) * 16);
                for i in (0..256).filter(|i| i % 2 == 0 && (i / 16) % 2 == 0) {
                    let (x, y) = (bx + i % 16, by + i / 16);
                    let win = window(&recon[t - 1].y, x as i32 + (m.0 >> 2), y as i32 + (m.1 >> 2));
                    ostats.add(ph, &win, rec.y.at(x, y) as f32);
                }
            }
            filt = ostats.solve(&prior, online_param("SPRUNG_ONLINE_RIDGE", 0.01), 200.0);
        }
        run.gap.end_frame(cur, &rec);
        recon.push(rec);
        mv_fields.push(mvs);
    }
    run.secs = t0.elapsed().as_secs_f64();
    run
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args[0] == "--train-aif" {
        return train_aif(&args[2..], &args[1]);
    }
    if args[0] == "--train-klt" {
        return train_klt(&args[2..], &args[1]);
    }
    let path = &args[0];
    let preds: Vec<(Pred, Opts)> = args[1]
        .split(',')
        .map(|s| match s.split_once('@') {
            Some((p, o)) => (Pred::parse(p), Opts::parse(o)),
            None => (Pred::parse(s), Opts::default()),
        })
        .collect();
    let qs: Vec<f32> = args[2].split(',').map(|s| s.parse().unwrap()).collect();
    let mut rd = Y4mReader::new(BufReader::new(File::open(path).unwrap())).unwrap();
    let mut frames: Vec<Frame> = Vec::new();
    let max_frames: usize = args.get(3).map_or(usize::MAX, |s| s.parse().unwrap());
    while frames.len() < max_frames
        && let Some(b) = rd.next_frame().unwrap()
    {
        frames.push(Frame::from_i420(rd.width, rd.height, &b));
    }
    let nf = (frames.len() - 1) as f64;
    for &(pred, opts) in &preds {
        for &q in &qs {
            let r = encode(&frames, pred, q, opts);
            let coef_bits: f64 =
                (0..COMPS).map(|k| entropy_bits(r.hist[k * WIDTH..(k + 1) * WIDTH].iter().map(|&x| x as u64))).sum::<f64>()
                    + r.escape_bits;
            let mode_bits = if r.mode_counts.len() > 1 { entropy_bits(r.mode_counts.values().copied()) } else { 0.0 };
            let cbf_bits: f64 = r.cbf.iter().flatten().map(|c| entropy_bits(c.iter().copied())).sum();
            let coef_bits = coef_bits + cbf_bits;
            let side = entropy_bits(r.mvd_counts.values().copied())
                + mode_bits
                + entropy_bits(r.class_counts.iter().copied())
                + r.global_bits
                + (0..3)
                    .map(|k| entropy_bits(r.wq_counts.iter().filter(|e| e.0.0 == k).map(|e| *e.1)))
                    .sum::<f64>()
                + {
                    let mut bands: HashMap<u8, Vec<u64>> = HashMap::new();
                    for (&(b, _), &c) in &r.field_counts {
                        bands.entry(b).or_default().push(c);
                    }
                    bands.values().map(|v| entropy_bits(v.iter().copied())).sum::<f64>()
                }
                + entropy_bits(r.node_counts.values().copied())
                + entropy_bits(r.mvp_idx.iter().copied());
            let mse: Vec<f64> = (0..3).map(|p| r.sse[p] / r.pixels[p] as f64).collect();
            let mut gauss = 0.0;
            for p in 0..3 {
                let comps: Vec<(f64, f64)> = (0..CLASSES * 64)
                    .map(|k| p * CLASSES * 64 + k)
                    .filter(|&i| r.n[i] > 0)
                    .map(|i| (r.n[i] as f64, r.sumsq[i] / r.n[i] as f64))
                    .collect();
                gauss += waterfill(&comps, r.sse[p]);
            }
            let modes: Vec<String> =
                [
                    (Mode::Mv, "mv"),
                    (Mode::Global, "global"),
                    (Mode::Bg, "bg"),
                    (Mode::Avg, "avg"),
                    (Mode::Extrap, "extrap"),
                    (Mode::Dct3d, "dct3d"),
                    (Mode::Back, "back"),
                    (Mode::Lsq, "lsq"),
                    (Mode::Split, "split"),
                    (Mode::Warp, "warp"),
                ]
                    .iter()
                    .map(|(m, n)| format!("\"{n}\":{}", r.mode_counts.get(m).copied().unwrap_or(0)))
                    .collect();
            println!(
                "{{\"pred\":\"{}\",\"q\":{q},\"mse\":[{:.4},{:.4},{:.4}],\"coef_bits\":{:.1},\"side_bits\":{:.1},\"gauss_bits\":{:.1},\"secs\":{:.2},\"mvp_idx\":{:?},\"gap\":{},{}}}",
                pred.name() + &opts.suffix(),
                mse[0],
                mse[1],
                mse[2],
                coef_bits / nf,
                side / nf,
                gauss / nf,
                r.secs,
                r.mvp_idx,
                gap_json(&r, &frames, nf),
                modes.join(",")
            );
        }
    }
}

/// Gap-analysis fields (see `docs/gap.md`), per coded frame.
fn gap_json(r: &Run, frames: &[Frame], nf: f64) -> String {
    let g = &r.gap;
    let mbs = ((frames[0].y.width / 16) * (frames[0].y.height / 16)) as f64 * nf;
    let ctx: Vec<String> = gap::CONTEXT_NAMES.iter().zip(g.bits()).map(|(n, b)| format!("\"{n}\":{:.1}", b / nf)).collect();
    format!(
        "{{\"adaptive\":{{{}}},\"slb\":{:.1},\"split\":[{:.1},{:.1},{:.1}],\"wmse\":{:.4},\"c_out_frac\":{:.4},\"me_pos_mb\":{:.1},\"rx_pos_mb\":{:.1},\"pred_mb\":{:.2},\"xform_mb\":{:.2},\"symbols\":{:.0}}}",
        ctx.join(","),
        g.shannon_lower_bound() / nf,
        g.split_bits[0] / nf,
        g.split_bits[1] / nf,
        g.split_bits[2] / nf,
        g.weighted_mse(),
        g.n_c_out as f64 / (g.n_c_in + g.n_c_out).max(1) as f64,
        r.me_pos as f64 / mbs,
        r.rx_pos as f64 / mbs,
        r.pred_evals.get() as f64 / mbs,
        r.xforms as f64 / mbs,
        g.symbols as f64 / nf,
    )
}
