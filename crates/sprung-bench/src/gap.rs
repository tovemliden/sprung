//! Gap analysis for the model codec (`docs/objective.md`, `docs/gap.md`).
//!
//! * Honest coefficient bits: adaptive binary models that learn as the stream
//!   goes (no probabilities for free), under several context choices.
//! * The quantizer's distance from the Shannon lower bound, per coefficient.
//! * The colour-weighted distortion of the objective.

use sprung::Frame;

// ---------------------------------------------------------------- coding --

/// Adaptive binary model (Krichevsky-Trofimov-like counts with halving).
#[derive(Clone, Copy)]
struct Bin {
    c: [f32; 2],
}

impl Bin {
    const NEW: Bin = Bin { c: [0.4, 0.4] };
    fn cost(&mut self, b: bool) -> f64 {
        let p = self.c[b as usize] / (self.c[0] + self.c[1]);
        self.c[b as usize] += 1.0;
        if self.c[0] + self.c[1] > 1024.0 {
            // Halve to keep adapting; the floor bounds the smallest
            // probability (about 1/2600, ~11 bits), as real coders do.
            self.c[0] = (self.c[0] * 0.5).max(0.4);
            self.c[1] = (self.c[1] * 0.5).max(0.4);
        }
        -(p as f64).log2()
    }
}

/// Bins per level context: significant, >1, >2, then 8 Exp-Golomb prefix bins.
const BINS: usize = 11;

/// One family of adaptive models: a context index selects BINS bins.
struct Family {
    bins: Vec<Bin>,
    bits: f64,
}

impl Family {
    fn new(ctxs: usize) -> Family {
        Family { bins: vec![Bin::NEW; ctxs * BINS], bits: 0.0 }
    }

    /// Codes one level; returns its bits (also added to the total).
    fn level(&mut self, ctx: usize, l: i64) -> f64 {
        let b = &mut self.bins[ctx * BINS..(ctx + 1) * BINS];
        let a = l.unsigned_abs();
        let mut bits = b[0].cost(a != 0);
        if a != 0 {
            bits += 1.0; // sign, bypass
            bits += b[1].cost(a > 1);
            if a > 1 {
                bits += b[2].cost(a > 2);
                if a > 2 {
                    // Exp-Golomb (k = 0) of a - 3: adaptive prefix, bypass suffix.
                    let v = a - 3 + 1;
                    let n = 63 - v.leading_zeros() as usize;
                    for i in 0..n {
                        bits += b[3 + i.min(7)].cost(true);
                    }
                    bits += b[3 + n.min(7)].cost(false);
                    bits += n as f64;
                }
            }
        }
        self.bits += bits;
        bits
    }

    fn flag(&mut self, ctx: usize, f: bool) -> f64 {
        let bits = self.bins[ctx * BINS].cost(f);
        self.bits += bits;
        bits
    }
}

pub const ZIGZAG: [usize; 64] = {
    let mut z = [0usize; 64];
    let (mut i, mut s) = (0, 0);
    while s < 15 {
        let mut k = 0;
        while k <= s {
            let (r, c) = if s % 2 == 0 { (s - k, k) } else { (k, s - k) };
            if r < 8 && c < 8 {
                z[i] = r * 8 + c;
                i += 1;
            }
            k += 1;
        }
        s += 1;
    }
    z
};

/// Context choices compared (names in `CONTEXT_NAMES`).
pub const CONTEXTS: usize = 5;
pub const CONTEXT_NAMES: [&str; CONTEXTS] = ["comp", "comp+nnz", "comp+nbr", "comp+prev", "comp+all"];

fn bucket3(v: i64) -> usize {
    v.unsigned_abs().min(2) as usize
}

/// Level maps of one plane (8x8 blocks), current and previous frame.
struct Levels {
    bw: usize,
    cur: Vec<[i16; 64]>,
    prev: Vec<[i16; 64]>,
}

pub struct Gap {
    fams: Vec<Family>,
    /// Coded-block-flag bits per context choice.
    cbf_bits: [f64; CONTEXTS],
    cbf_fams: Vec<Family>,
    levels: [Levels; 3],
    /// Adaptive bits (context "comp") split: luma, chroma in-range, chroma out-of-range.
    pub split_bits: [f64; 3],
    pub symbols: u64,
    // Quantizer: per component histogram of round(coef) and squared error.
    hist: Vec<u32>,
    n: Vec<u64>,
    err: Vec<f64>,
    sumsq: Vec<f64>,
    // Colour distortion.
    pub sse_y: f64,
    pub sse_c_in: f64,
    pub d_c_out: f64,
    pub n_y: u64,
    pub n_c_in: u64,
    pub n_c_out: u64,
    /// Original chroma samples outside the wood range, current frame (per chroma 4:2:0 sample).
    out_mask: Vec<bool>,
    cw: usize,
}

const HMAX: i32 = 1024;
const HW: usize = 2 * HMAX as usize + 1;

impl Gap {
    pub fn new(w: usize, h: usize, comps: usize) -> Gap {
        let lv = |bw: usize, bh: usize| Levels { bw, cur: vec![[0; 64]; bw * bh], prev: vec![[0; 64]; bw * bh] };
        Gap {
            fams: (0..CONTEXTS).map(|k| Family::new(comps * [1, 4, 3, 3, 36][k])).collect(),
            cbf_bits: [0.0; CONTEXTS],
            cbf_fams: (0..CONTEXTS).map(|_| Family::new(3 * 8 * 4 * 3)).collect(),
            levels: [lv(w / 8, h / 8), lv(w / 16, h / 16), lv(w / 16, h / 16)],
            split_bits: [0.0; 3],
            symbols: 0,
            hist: vec![0; comps * HW],
            n: vec![0; comps],
            err: vec![0.0; comps],
            sumsq: vec![0.0; comps],
            sse_y: 0.0,
            sse_c_in: 0.0,
            d_c_out: 0.0,
            n_y: 0,
            n_c_in: 0,
            n_c_out: 0,
            out_mask: vec![false; (w / 2) * (h / 2)],
            cw: w / 2,
        }
    }

    /// Call before coding frame `cur`: classifies its colours.
    pub fn begin_frame(&mut self, cur: &Frame) {
        for l in &mut self.levels {
            std::mem::swap(&mut l.cur, &mut l.prev);
        }
        let cw = self.cw;
        for cy in 0..self.out_mask.len() / cw {
            for cx in 0..cw {
                let y = luma_avg(cur, cx, cy);
                self.out_mask[cy * cw + cx] = !in_wood_range(y, cur.u.at(cx, cy), cur.v.at(cx, cy));
            }
        }
    }

    /// Whether a chroma 8x8 block (top-left in chroma samples) is mostly out of range.
    pub fn chroma_block_out(&self, x0: usize, y0: usize) -> bool {
        let mut n = 0;
        for y in y0..y0 + 8 {
            for x in x0..x0 + 8 {
                n += self.out_mask[y * self.cw + x] as usize;
            }
        }
        n > 32
    }

    /// One transform block: quantized levels, raw and dequantized coefficients.
    /// `comp0` is the component index of frequency 0 (component = comp0 + f).
    #[allow(clippy::too_many_arguments)]
    pub fn block(&mut self, plane: usize, class: usize, x0: usize, y0: usize, comp0: usize, levels: &[i64; 64], co: &[f32; 64], deq: &[f32; 64]) {
        for f in 0..64 {
            let k = comp0 + f;
            let b = (co[f].round() as i32).clamp(-HMAX, HMAX) + HMAX;
            self.hist[k * HW + b as usize] += 1;
            self.n[k] += 1;
            self.err[k] += ((co[f] - deq[f]) as f64).powi(2);
            self.sumsq[k] += (co[f] as f64).powi(2);
        }
        let (bx, by) = (x0 / 8, y0 / 8);
        let lv = &self.levels[plane];
        let bw = lv.bw;
        let idx = by * bw + bx;
        let left = if bx > 0 { Some(lv.cur[idx - 1]) } else { None };
        let above = if by > 0 { Some(lv.cur[idx - bw]) } else { None };
        let prev = lv.prev[idx];
        let coded = levels.iter().any(|&l| l != 0);
        let nb_coded = |b: Option<[i16; 64]>| b.is_some_and(|b| b.iter().any(|&l| l != 0)) as usize;
        let cbf_ctx_base = plane * 8 + class;
        let prev_coded = prev.iter().any(|&l| l != 0) as usize;
        let cbf_ctx = [
            cbf_ctx_base,
            cbf_ctx_base,
            cbf_ctx_base * 3 + nb_coded(left) + nb_coded(above),
            cbf_ctx_base * 2 + prev_coded,
            (cbf_ctx_base * 3 + nb_coded(left) + nb_coded(above)) * 2 + prev_coded,
        ];
        let mut a_bits = 0.0;
        for k in 0..CONTEXTS {
            let b = self.cbf_fams[k].flag(cbf_ctx[k], coded);
            self.cbf_bits[k] += b;
            if k == 0 {
                a_bits += b;
            }
        }
        let mut stored = [0i16; 64];
        if coded {
            let mut nnz = 0usize;
            for &f in &ZIGZAG {
                let l = levels[f];
                let comp = comp0 + f;
                let nb = bucket3(left.map_or(0, |b| b[f] as i64)) + bucket3(above.map_or(0, |b| b[f] as i64));
                let nb = nb.min(2);
                let pv = bucket3(prev[f] as i64);
                let nz = nnz.min(3);
                let ctx = [comp, comp * 4 + nz, comp * 3 + nb, comp * 3 + pv, ((comp * 4 + nz) * 3 + nb) * 3 + pv];
                for k in 0..CONTEXTS {
                    let b = self.fams[k].level(ctx[k], l);
                    if k == 0 {
                        a_bits += b;
                    }
                }
                self.symbols += 1;
                nnz += (l != 0) as usize;
                stored[f] = l.clamp(-32767, 32767) as i16;
            }
        }
        self.levels[plane].cur[idx] = stored;
        let part = if plane == 0 {
            0
        } else if self.chroma_block_out(x0, y0) {
            2
        } else {
            1
        };
        self.split_bits[part] += a_bits;
    }

    /// Call after frame `rec` (the reconstruction of `cur`) is complete.
    pub fn end_frame(&mut self, cur: &Frame, rec: &Frame) {
        for (a, b) in cur.y.data.iter().zip(&rec.y.data) {
            self.sse_y += (*a as f64 - *b as f64).powi(2);
        }
        self.n_y += cur.y.data.len() as u64;
        let cw = self.cw;
        for cy in 0..self.out_mask.len() / cw {
            for cx in 0..cw {
                let (u0, v0) = (cur.u.at(cx, cy) as f64, cur.v.at(cx, cy) as f64);
                let (u1, v1) = (rec.u.at(cx, cy) as f64, rec.v.at(cx, cy) as f64);
                let e = (u0 - u1).powi(2) + (v0 - v1).powi(2);
                if !self.out_mask[cy * cw + cx] {
                    self.sse_c_in += e;
                    self.n_c_in += 1;
                } else {
                    self.n_c_out += 1;
                    let y1 = luma_avg(rec, cx, cy);
                    if in_wood_range(y1, rec.u.at(cx, cy), rec.v.at(cx, cy)) {
                        // A non-wood colour decoded as wood: always a full error.
                        self.d_c_out += e.max(OUT_STEP * OUT_STEP);
                    } else if coarse(u0) != coarse(u1) || coarse(v0) != coarse(v1) {
                        self.d_c_out += e;
                    }
                }
            }
        }
    }

    /// Bits of coefficient levels plus coded-block flags, per context choice.
    pub fn bits(&self) -> [f64; CONTEXTS] {
        std::array::from_fn(|k| self.fams[k].bits + self.cbf_bits[k])
    }

    /// Shannon lower bound (memoryless, per component) on the bits for the
    /// achieved per-component distortion, and the static (free-probability)
    /// entropy of a uniform-reconstruction scalar quantizer is computed by the
    /// caller. Differential entropy is estimated from a unit-bin histogram and
    /// capped by the Gaussian maximum for the component's variance.
    pub fn shannon_lower_bound(&self) -> f64 {
        let mut total = 0.0;
        for k in 0..self.n.len() {
            let n = self.n[k];
            if n == 0 {
                continue;
            }
            let h_bins: f64 = {
                let hs = &self.hist[k * HW..(k + 1) * HW];
                let nn = n as f64;
                hs.iter().filter(|&&c| c > 0).map(|&c| -(c as f64 / nn) * (c as f64 / nn).log2()).sum()
            };
            let var = (self.sumsq[k] / n as f64).max(1e-9);
            let two_pi_e = 2.0 * std::f64::consts::PI * std::f64::consts::E;
            let h = h_bins.min(0.5 * (two_pi_e * var).log2());
            let d = (self.err[k] / n as f64).max(1e-9);
            total += n as f64 * (h - 0.5 * (two_pi_e * d).log2()).max(0.0);
        }
        total
    }

    /// Colour-weighted distortion per luma pixel (objective, `docs/objective.md`).
    pub fn weighted_mse(&self) -> f64 {
        (self.sse_y + CHROMA_WEIGHT * (self.sse_c_in + self.d_c_out)) / self.n_y.max(1) as f64
    }
}

// ---------------------------------------------------------------- colour --

/// Weight of a chroma error (per chroma sample, U and V summed) relative to a
/// luma error (per luma pixel).
pub const CHROMA_WEIGHT: f64 = 0.25;
/// Step of the coarse grid for out-of-range colours, in Cb/Cr code values
/// (256 / 32 = 8 levels per axis).
pub const OUT_STEP: f64 = 32.0;

fn coarse(v: f64) -> i64 {
    (v / OUT_STEP).floor() as i64
}

fn luma_avg(f: &Frame, cx: usize, cy: usize) -> u8 {
    let (x, y) = (cx * 2, cy * 2);
    ((f.y.at(x, y) as u32 + f.y.at(x + 1, y) as u32 + f.y.at(x, y + 1) as u32 + f.y.at(x + 1, y + 1) as u32 + 2) / 4) as u8
}

/// CIELAB (D65) of a BT.601 limited-range Y'CbCr sample, assuming sRGB primaries
/// and transfer.
pub fn lab(y: u8, u: u8, v: u8) -> (f64, f64, f64) {
    let (y, cb, cr) = (1.164 * (y as f64 - 16.0), u as f64 - 128.0, v as f64 - 128.0);
    let rgb = [y + 1.596 * cr, y - 0.392 * cb - 0.813 * cr, y + 2.017 * cb];
    let lin = rgb.map(|c| {
        let c = (c / 255.0).clamp(0.0, 1.0);
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    });
    let x = 0.4124 * lin[0] + 0.3576 * lin[1] + 0.1805 * lin[2];
    let yy = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
    let z = 0.0193 * lin[0] + 0.1192 * lin[1] + 0.9505 * lin[2];
    let f = |t: f64| if t > 0.008856 { t.cbrt() } else { 7.787 * t + 16.0 / 116.0 };
    let (fx, fy, fz) = (f(x / 0.95047), f(yy), f(z / 1.08883));
    (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))
}

/// Provisional wood colour range (`docs/objective.md`): near-neutral colours
/// (greys, weathered or stained wood) or warm hues (red-orange to yellow) of
/// moderate chroma.
pub fn in_wood_range(y: u8, u: u8, v: u8) -> bool {
    let (_, a, b) = lab(y, u, v);
    let c = (a * a + b * b).sqrt();
    if c <= 10.0 {
        return true;
    }
    let h = b.atan2(a).to_degrees();
    (20.0..=100.0).contains(&h) && c <= 50.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wood_range() {
        // Pale softwood board, roughly L* 77, a* 4, b* 15: in range.
        assert!(in_wood_range(190, 112, 136));
        // Grey: in range.
        assert!(in_wood_range(120, 128, 128));
        // Saturated green and blue: out.
        assert!(!in_wood_range(150, 60, 60));
        assert!(!in_wood_range(60, 200, 110));
        let (l, a, b) = lab(190, 112, 136);
        assert!((60.0..90.0).contains(&l) && a.abs() < 15.0 && (5.0..30.0).contains(&b), "{l} {a} {b}");
    }

    #[test]
    fn adaptive_costs_converge() {
        let mut f = Family::new(1);
        for _ in 0..10000 {
            f.level(0, 0);
        }
        assert!(f.bits < 100.0);
        assert_eq!(ZIGZAG[..6], [0, 1, 8, 16, 9, 2]);
    }
}
