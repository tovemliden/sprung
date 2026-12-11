//! Context modelling and coding of quantized 8x8 coefficient blocks and intra
//! modes (normative). Encoder and decoder share [`Contexts`] and mirror each
//! other call for call.

use crate::intra::Mode;
use crate::rc::{self, PROB_INIT, Prob};

/// Plane class: 0 = luma, 1 = chroma.
pub type PlaneClass = usize;

/// Zigzag scan: `ZIGZAG[i]` is the raster index of the i-th coefficient.
pub const ZIGZAG: [usize; 64] = {
    let mut z = [0usize; 64];
    let mut i = 0;
    let mut s: usize = 0; // anti-diagonal: row + col
    while s < 15 {
        let lo = s.saturating_sub(7);
        let hi = if s < 7 { s } else { 7 };
        let mut k = 0;
        while k <= hi - lo {
            // Odd diagonals go down-left (row increasing), even ones up-right.
            let row = if s % 2 == 1 { lo + k } else { hi - k };
            z[i] = row * 8 + (s - row);
            i += 1;
            k += 1;
        }
        s += 1;
    }
    z
};

/// Exp-Golomb prefix contexts per plane class.
const EG_CTX: usize = 16;
/// Longest allowed Exp-Golomb prefix (bounds decoding of corrupt input).
pub const EG_MAX_PREFIX: u32 = 20;

#[derive(Clone)]
pub struct Contexts {
    cbf: [[Prob; 3]; 2],
    last: [[Prob; 64]; 2],
    sig: [[Prob; 64]; 2],
    gt1: [[Prob; 5]; 2],
    gt2: [[Prob; 5]; 2],
    eg: [[Prob; EG_CTX]; 2],
    luma_mode: [Prob; 3],
    chroma_mode: [Prob; 3],
}

impl Default for Contexts {
    fn default() -> Self {
        Contexts {
            cbf: [[PROB_INIT; 3]; 2],
            last: [[PROB_INIT; 64]; 2],
            sig: [[PROB_INIT; 64]; 2],
            gt1: [[PROB_INIT; 5]; 2],
            gt2: [[PROB_INIT; 5]; 2],
            eg: [[PROB_INIT; EG_CTX]; 2],
            luma_mode: [PROB_INIT; 3],
            chroma_mode: [PROB_INIT; 3],
        }
    }
}

fn mode_probs(ctx: &mut Contexts, chroma: bool) -> &mut [Prob; 3] {
    if chroma {
        &mut ctx.chroma_mode
    } else {
        &mut ctx.luma_mode
    }
}

pub fn encode_mode(enc: &mut rc::Encoder, ctx: &mut Contexts, chroma: bool, m: Mode) {
    let p = mode_probs(ctx, chroma);
    let i = m as usize;
    enc.bit(&mut p[0], i >> 1 != 0);
    enc.bit(&mut p[1 + (i >> 1)], i & 1 != 0);
}

pub fn decode_mode(dec: &mut rc::Decoder, ctx: &mut Contexts, chroma: bool) -> Mode {
    let p = mode_probs(ctx, chroma);
    let hi = dec.bit(&mut p[0]) as usize;
    let lo = dec.bit(&mut p[1 + hi]) as usize;
    Mode::from_index((hi * 2 + lo) as u32)
}

/// Encode a block given in zigzag order. `nctx` (0..=2) = number of coded
/// neighbouring blocks (left, top) of the same plane.
pub fn encode_block(
    enc: &mut rc::Encoder,
    ctx: &mut Contexts,
    pc: PlaneClass,
    nctx: usize,
    scan: &[i32; 64],
) {
    let last = scan.iter().rposition(|&l| l != 0);
    enc.bit(&mut ctx.cbf[pc][nctx], last.is_some());
    let Some(last) = last else { return };

    let mut node = 1;
    for b in (0..6).rev() {
        let bit = (last >> b) & 1;
        enc.bit(&mut ctx.last[pc][node], bit != 0);
        node = node * 2 + bit;
    }
    for i in 0..last {
        enc.bit(&mut ctx.sig[pc][i], scan[i] != 0);
    }
    let (mut ones, mut big) = (0usize, 0usize);
    for i in (0..=last).rev() {
        let l = scan[i];
        if l == 0 {
            continue;
        }
        let a = l.unsigned_abs();
        let c1 = if big > 0 { 0 } else { (1 + ones).min(4) };
        enc.bit(&mut ctx.gt1[pc][c1], a > 1);
        if a > 1 {
            enc.bit(&mut ctx.gt2[pc][big.min(4)], a > 2);
            if a > 2 {
                encode_eg0(enc, &mut ctx.eg[pc], a - 3);
            }
            big += 1;
        } else {
            ones += 1;
        }
        enc.direct((l < 0) as u32, 1);
    }
}

/// Decode a block into zigzag order. Returns false if it has no coefficients.
pub fn decode_block(
    dec: &mut rc::Decoder,
    ctx: &mut Contexts,
    pc: PlaneClass,
    nctx: usize,
    scan: &mut [i32; 64],
) -> Result<bool, ()> {
    *scan = [0; 64];
    if !dec.bit(&mut ctx.cbf[pc][nctx]) {
        return Ok(false);
    }
    let mut node = 1;
    for _ in 0..6 {
        node = node * 2 + dec.bit(&mut ctx.last[pc][node]) as usize;
    }
    let last = node - 64;
    for i in 0..last {
        scan[i] = dec.bit(&mut ctx.sig[pc][i]) as i32;
    }
    scan[last] = 1;
    let (mut ones, mut big) = (0usize, 0usize);
    for i in (0..=last).rev() {
        if scan[i] == 0 {
            continue;
        }
        let c1 = if big > 0 { 0 } else { (1 + ones).min(4) };
        let mut a = 1u32;
        if dec.bit(&mut ctx.gt1[pc][c1]) {
            a = 2;
            if dec.bit(&mut ctx.gt2[pc][big.min(4)]) {
                a = 3 + decode_eg0(dec, &mut ctx.eg[pc])?;
            }
            big += 1;
        } else {
            ones += 1;
        }
        if a > crate::transform::LEVEL_MAX as u32 {
            return Err(());
        }
        let neg = dec.direct(1) != 0;
        scan[i] = if neg { -(a as i32) } else { a as i32 };
    }
    Ok(true)
}

fn encode_eg0(enc: &mut rc::Encoder, p: &mut [Prob; EG_CTX], v: u32) {
    let n = 31 - (v + 1).leading_zeros(); // floor(log2(v + 1))
    for j in 0..n {
        enc.bit(&mut p[(j as usize).min(EG_CTX - 1)], true);
    }
    enc.bit(&mut p[(n as usize).min(EG_CTX - 1)], false);
    enc.direct(v + 1 - (1 << n), n);
}

fn decode_eg0(dec: &mut rc::Decoder, p: &mut [Prob; EG_CTX]) -> Result<u32, ()> {
    let mut n = 0u32;
    while dec.bit(&mut p[(n as usize).min(EG_CTX - 1)]) {
        n += 1;
        if n > EG_MAX_PREFIX {
            return Err(());
        }
    }
    Ok((1 << n) - 1 + dec.direct(n))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zigzag_is_jpeg_order() {
        assert_eq!(&ZIGZAG[..10], &[0, 1, 8, 16, 9, 2, 3, 10, 17, 24]);
        assert_eq!(ZIGZAG[63], 63);
        let mut seen = [false; 64];
        for &z in &ZIGZAG {
            assert!(!seen[z]);
            seen[z] = true;
        }
    }

    #[test]
    fn block_roundtrip() {
        let blocks: Vec<[i32; 64]> = vec![
            [0; 64],
            std::array::from_fn(|i| if i == 0 { 5 } else { 0 }),
            std::array::from_fn(|i| if i == 63 { -1 } else { 0 }),
            std::array::from_fn(|i| ((i as i32 * 37) % 11 - 5) * if i % 3 == 0 { 300 } else { 1 }),
            std::array::from_fn(|i| if i < 10 { 1 - 2 * (i as i32 % 2) } else { 0 }),
        ];
        let mut enc = rc::Encoder::new();
        let mut ctx = Contexts::default();
        for (k, b) in blocks.iter().enumerate() {
            encode_block(&mut enc, &mut ctx, k % 2, k % 3, b);
            encode_mode(&mut enc, &mut ctx, k % 2 == 1, Mode::from_index(k as u32));
        }
        let bytes = enc.finish();
        let mut dec = rc::Decoder::new(&bytes);
        let mut ctx = Contexts::default();
        for (k, b) in blocks.iter().enumerate() {
            let mut s = [0; 64];
            let coded = decode_block(&mut dec, &mut ctx, k % 2, k % 3, &mut s).unwrap();
            assert_eq!(coded, b.iter().any(|&v| v != 0));
            assert_eq!(&s, b);
            assert_eq!(
                decode_mode(&mut dec, &mut ctx, k % 2 == 1),
                Mode::from_index(k as u32)
            );
        }
    }
}
