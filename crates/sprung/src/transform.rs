//! Quantization and the integer 8x8 inverse transform (normative).
//!
//! Coefficients are indexed `[u * 8 + v]`, `u` = vertical frequency. The
//! encoder's forward transform is `C·X·Cᵀ` in floating point with
//! `C = M8 / (64·√8)` (any backend, see `sprung_kernels::dct`); the decoder and the encoder's
//! reconstruction use the exact integer inverse below, so they match bit for bit.
//!
//! Dequantized coefficients live in the "x16 orthonormal" domain (`D ≈ 16·Y`),
//! and the inverse uses the HEVC 8x8 integer DCT matrix (≈ 181·C) with shifts
//! 7 and 12: `181² · 16 / 2¹⁹ ≈ 1`.

pub const QP_MAX: u8 = 51;

pub use sprung_kernels::dct::M8;

/// `round(160 · 2^(i/6))`: dequant scale for `qp % 6`.
const QS: [i64; 6] = [160, 180, 202, 226, 254, 285];

/// Largest coded level magnitude.
pub const LEVEL_MAX: i32 = 1 << 14;

/// Quantizer step size in the orthonormal DCT domain (`0.625 · 2^(qp/6)`, as
/// in H.264), exactly as implied by the integer dequantizer.
pub fn qstep(qp: u8) -> f32 {
    (QS[(qp % 6) as usize] << (qp / 6)) as f32 / 256.0
}

/// Dequantize one level into the x16 domain, clamped to i16.
#[inline]
pub fn dequant(level: i32, qp: u8) -> i32 {
    let mag = ((level.unsigned_abs() as i64 * QS[(qp % 6) as usize]) << (qp / 6)) >> 4;
    let mag = mag.min(i16::MAX as i64) as i32;
    if level < 0 { -mag } else { mag }
}

/// Deadzone quantizer (encoder only): `floor(|y|/qstep + rounding)`.
/// Returns whether any level is nonzero.
pub fn quantize(y: &[f32; 64], qp: u8, rounding: f32, levels: &mut [i32; 64]) -> bool {
    let inv = 1.0 / qstep(qp);
    let mut nz = false;
    for (l, &c) in levels.iter_mut().zip(y) {
        let a = ((c.abs() * inv + rounding) as i32).min(LEVEL_MAX);
        *l = if c < 0.0 { -a } else { a };
        nz |= a != 0;
    }
    nz
}

#[inline]
fn clip16(x: i32) -> i32 {
    x.clamp(i16::MIN as i32, i16::MAX as i32)
}

/// Exact integer inverse transform of dequantized coefficients `d`.
pub fn inverse8x8(d: &[i32; 64], out: &mut [i32; 64]) {
    let mut t = [0i32; 64];
    // Columns: t[i][v] = Σ_u M[u][i]·d[u][v], >> 7.
    for v in 0..8 {
        for i in 0..8 {
            let mut s = 0i32;
            for u in 0..8 {
                s += M8[u][i] * d[u * 8 + v];
            }
            t[i * 8 + v] = clip16((s + 64) >> 7);
        }
    }
    // Rows: out[i][j] = Σ_v M[v][j]·t[i][v], >> 12.
    for i in 0..8 {
        for j in 0..8 {
            let mut s = 0i32;
            for v in 0..8 {
                s += M8[v][j] * t[i * 8 + v];
            }
            out[i * 8 + j] = clip16((s + 2048) >> 12);
        }
    }
}

/// Reconstruct a block: `pred + inverse(dequant(levels))`, clipped to 8 bits.
/// Shared by encoder and decoder. `levels` in raster order; `None` = no residual.
pub fn reconstruct(levels: Option<&[i32; 64]>, qp: u8, pred: &[u8; 64], out: &mut [u8; 64]) {
    let Some(levels) = levels else {
        *out = *pred;
        return;
    };
    let d: [i32; 64] = std::array::from_fn(|i| dequant(levels[i], qp));
    let mut r = [0i32; 64];
    inverse8x8(&d, &mut r);
    for i in 0..64 {
        out[i] = (pred[i] as i32 + r[i]).clamp(0, 255) as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sprung_kernels::dct::fdct8x8_reference;

    #[test]
    fn forward_then_inverse_is_near_identity() {
        let mut x = 99u32;
        for _ in 0..200 {
            let blk: [i16; 64] = std::array::from_fn(|_| {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                ((x >> 16) % 511) as i16 - 255
            });
            let y = fdct8x8_reference(&blk);
            // Unquantized: D = 16·Y.
            let d: [i32; 64] = std::array::from_fn(|i| (y[i] * 16.0).round() as i32);
            let mut r = [0i32; 64];
            inverse8x8(&d, &mut r);
            for i in 0..64 {
                assert!((r[i] - blk[i] as i32).abs() <= 1, "{} vs {}", r[i], blk[i]);
            }
        }
    }

    #[test]
    fn qstep_matches_dequant() {
        for qp in 0..=QP_MAX {
            let d = dequant(100, qp) as f32 / 16.0 / 100.0;
            let rel = (d - qstep(qp)).abs() / qstep(qp);
            assert!(rel < 0.01 || dequant(100, qp) == i16::MAX as i32, "qp {qp}");
        }
        assert!((qstep(4) - 1.0).abs() < 0.01);
    }
}
