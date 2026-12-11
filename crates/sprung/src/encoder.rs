//! Encoder for bitstream v0 (intra frames).

use crate::bitstream::{FrameHeader, FrameKind};
use crate::coeffs::{Contexts, ZIGZAG, encode_block, encode_mode};
use crate::decoder::CbfGrid;
use crate::frame::{Frame, Plane};
use crate::intra::{Mode, Neighbors, predict};
use crate::rc;
use crate::transform::{QP_MAX, quantize, reconstruct};
use sprung_kernels::dct::{FdctFn, FdctImpl};

#[derive(Clone, Copy, Debug)]
pub struct EncoderConfig {
    /// Quantizer, 0 (finest) ..= 51.
    pub qp: u8,
    /// Quantizer rounding offset for intra blocks (0.5 = round to nearest;
    /// smaller values zero out more small coefficients).
    pub intra_rounding: f32,
}

impl Default for EncoderConfig {
    fn default() -> Self {
        EncoderConfig {
            qp: 27,
            intra_rounding: 1.0 / 3.0,
        }
    }
}

pub struct Encoder {
    cfg: EncoderConfig,
    fdct: FdctFn,
    recon: Option<Frame>,
}

/// Best single-block forward DCT available. AMX is not used: intra blocks
/// are coded one at a time, and AMX only pays off on large batches.
fn pick_fdct() -> FdctFn {
    [FdctImpl::Avx512, FdctImpl::Avx2, FdctImpl::Scalar]
        .into_iter()
        .find(|i| i.supported())
        .unwrap()
        .func()
}

/// Sum of absolute 8x8 Hadamard-transformed differences.
fn satd8(src: &[u8; 64], pred: &[u8; 64]) -> u32 {
    let mut d: [i32; 64] = std::array::from_fn(|i| src[i] as i32 - pred[i] as i32);
    for pass in 0..2 {
        for line in 0..8 {
            let idx = |k: usize| {
                if pass == 0 {
                    line * 8 + k
                } else {
                    k * 8 + line
                }
            };
            let mut v: [i32; 8] = std::array::from_fn(|k| d[idx(k)]);
            let mut h = 1;
            while h < 8 {
                for i in (0..8).step_by(h * 2) {
                    for j in i..i + h {
                        let (a, b) = (v[j], v[j + h]);
                        v[j] = a + b;
                        v[j + h] = a - b;
                    }
                }
                h *= 2;
            }
            for k in 0..8 {
                d[idx(k)] = v[k];
            }
        }
    }
    d.iter().map(|v| v.unsigned_abs()).sum::<u32>() / 8
}

impl Encoder {
    pub fn new(cfg: EncoderConfig) -> Self {
        assert!(cfg.qp <= QP_MAX, "qp out of range");
        Encoder {
            cfg,
            fdct: pick_fdct(),
            recon: None,
        }
    }

    /// The decoder's view of the last encoded frame.
    pub fn recon(&self) -> Option<&Frame> {
        self.recon.as_ref()
    }

    /// Encode one frame as a self-contained packet.
    pub fn encode(&mut self, f: &Frame) -> Vec<u8> {
        let qp = self.cfg.qp;
        let mut out = Vec::new();
        FrameHeader {
            kind: FrameKind::Intra,
            qp,
            width: f.width as u16,
            height: f.height as u16,
        }
        .write(&mut out);

        let mut enc = rc::Encoder::new();
        let mut ctx = Contexts::default();
        let mut rec = Frame::new(f.width, f.height);
        let mut cbf = [
            CbfGrid::new(&rec.y),
            CbfGrid::new(&rec.u),
            CbfGrid::new(&rec.v),
        ];
        let mut bc = BlockCoder {
            fdct: self.fdct,
            qp,
            rounding: self.cfg.intra_rounding,
        };

        for mby in 0..f.mb_rows() {
            for mbx in 0..f.mb_cols() {
                for sub in 0..4 {
                    let (x, y) = (mbx * 16 + (sub & 1) * 8, mby * 16 + (sub >> 1) * 8);
                    let nb = Neighbors::of(&rec.y, x, y);
                    let src = f.y.block8(x, y);
                    let (m, pred) = best_mode(&[(&nb, &src)]);
                    encode_mode(&mut enc, &mut ctx, false, m);
                    bc.code(
                        &mut enc,
                        &mut ctx,
                        0,
                        &mut cbf[0],
                        &mut rec.y,
                        x,
                        y,
                        &src,
                        &pred[0],
                    );
                }
                let (x, y) = (mbx * 8, mby * 8);
                let nbu = Neighbors::of(&rec.u, x, y);
                let nbv = Neighbors::of(&rec.v, x, y);
                let (su, sv) = (f.u.block8(x, y), f.v.block8(x, y));
                let (m, pred) = best_mode(&[(&nbu, &su), (&nbv, &sv)]);
                encode_mode(&mut enc, &mut ctx, true, m);
                let [cbf_u, cbf_v] = &mut cbf[1..] else {
                    unreachable!()
                };
                bc.code(
                    &mut enc, &mut ctx, 1, cbf_u, &mut rec.u, x, y, &su, &pred[0],
                );
                bc.code(
                    &mut enc, &mut ctx, 1, cbf_v, &mut rec.v, x, y, &sv, &pred[1],
                );
            }
        }
        out.extend_from_slice(&enc.finish());
        self.recon = Some(rec);
        out
    }
}

/// Pick the allowed mode with the lowest total SATD over the given blocks
/// (which share availability). Returns the predictions too.
fn best_mode(blocks: &[(&Neighbors, &[u8; 64])]) -> (Mode, Vec<[u8; 64]>) {
    let mut best: Option<(u32, Mode, Vec<[u8; 64]>)> = None;
    for m in Mode::ALL {
        if !blocks[0].0.allows(m) {
            continue;
        }
        let mut cost = 0;
        let preds: Vec<[u8; 64]> = blocks
            .iter()
            .map(|(nb, src)| {
                let mut p = [0u8; 64];
                predict(m, nb, &mut p);
                cost += satd8(src, &p);
                p
            })
            .collect();
        if best.as_ref().is_none_or(|b| cost < b.0) {
            best = Some((cost, m, preds));
        }
    }
    let (_, m, p) = best.unwrap();
    (m, p)
}

struct BlockCoder {
    fdct: FdctFn,
    qp: u8,
    rounding: f32,
}

impl BlockCoder {
    /// Transform, quantize and code one residual block; write its
    /// reconstruction into `rec`.
    #[allow(clippy::too_many_arguments)]
    fn code(
        &mut self,
        enc: &mut rc::Encoder,
        ctx: &mut Contexts,
        pc: usize,
        cbf: &mut CbfGrid,
        rec: &mut Plane,
        x: usize,
        y: usize,
        src: &[u8; 64],
        pred: &[u8; 64],
    ) {
        let res: [i16; 64] = std::array::from_fn(|i| src[i] as i16 - pred[i] as i16);
        let mut coefs = [[0f32; 64]];
        (self.fdct)(std::slice::from_ref(&res), &mut coefs);
        let mut levels = [0i32; 64];
        let nz = quantize(&coefs[0], self.qp, self.rounding, &mut levels);
        let scan: [i32; 64] = std::array::from_fn(|i| levels[ZIGZAG[i]]);
        encode_block(enc, ctx, pc, cbf.ctx(x, y), &scan);
        cbf.set(x, y, nz);
        let mut out = [0u8; 64];
        reconstruct(nz.then_some(&levels), self.qp, pred, &mut out);
        rec.put_block8(x, y, &out);
    }
}
