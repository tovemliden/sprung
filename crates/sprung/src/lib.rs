//! sprung: a minimal, fast video codec for live streams.
//!
//! Bitstream v0: intra frames only (see `docs/DESIGN.md`). 8-bit 4:2:0.

// Index loops mirror the codec math; keep them.
#![allow(clippy::needless_range_loop)]

pub mod bitstream;
mod coeffs;
pub mod decoder;
pub mod encoder;
pub mod frame;
mod intra;
pub mod rc;
pub mod transform;
pub mod y4m;

pub use bitstream::DecodeError;
pub use decoder::Decoder;
pub use encoder::{Encoder, EncoderConfig};
pub use frame::{Frame, Plane};

/// PSNR (dB) of two equally sized 8-bit sample buffers; 100 if identical.
pub fn psnr(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let sse: u64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| (x as i64 - y as i64).pow(2) as u64)
        .sum();
    mse_to_psnr(sse as f64 / a.len() as f64)
}

pub fn mse_to_psnr(mse: f64) -> f64 {
    if mse == 0.0 {
        100.0
    } else {
        10.0 * (255.0f64 * 255.0 / mse).log10()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_frame(w: usize, h: usize, seed: u32) -> Frame {
        // Smooth gradients + texture + noise: exercises all modes.
        let mut x = seed;
        let data: Vec<u8> = (0..Frame::i420_len(w, h))
            .map(|i| {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                let (px, py) = (i % w, (i / w) % h.max(1));
                let base =
                    (px * 3 + py * 2) as u32 + if (px / 8 + py / 8) % 3 == 0 { 60 } else { 0 };
                (base + (x >> 28)) as u8
            })
            .collect();
        Frame::from_i420(w, h, &data)
    }

    #[test]
    fn encode_decode_matches_recon() {
        for (w, h) in [(64, 48), (35, 19), (16, 16)] {
            for qp in [0, 20, 35, 51] {
                let f = test_frame(w, h, qp as u32 + w as u32);
                let mut enc = Encoder::new(EncoderConfig {
                    qp,
                    ..Default::default()
                });
                let pkt = enc.encode(&f);
                let dec = Decoder::new().decode(&pkt).unwrap();
                assert_eq!(&dec, enc.recon().unwrap(), "{w}x{h} qp {qp}");
                let p = psnr(&f.to_i420(), &dec.to_i420());
                if qp == 0 {
                    assert!(p > 45.0, "qp0 psnr {p}");
                }
            }
        }
    }

    #[test]
    fn corrupt_input_never_panics() {
        let f = test_frame(48, 32, 1);
        let pkt = Encoder::new(EncoderConfig::default()).encode(&f);
        let mut x = 7u32;
        for _ in 0..300 {
            let mut p = pkt.clone();
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            let i = bitstream::HEADER_LEN + (x as usize >> 8) % (p.len() - bitstream::HEADER_LEN);
            p[i] ^= 1 << (x % 8);
            let _ = Decoder::new().decode(&p);
            let _ = Decoder::new().decode(&p[..i]);
        }
    }
}
