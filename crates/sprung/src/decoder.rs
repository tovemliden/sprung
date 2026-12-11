//! Decoder for bitstream v0 (intra frames).

use crate::bitstream::{DecodeError, FrameHeader};
use crate::coeffs::{Contexts, ZIGZAG, decode_block, decode_mode};
use crate::frame::{Frame, Plane};
use crate::intra::{Neighbors, predict};
use crate::rc;
use crate::transform::reconstruct;

/// Coded-block flags of one plane, one entry per 8x8 block.
pub(crate) struct CbfGrid {
    cols: usize,
    flags: Vec<bool>,
}

impl CbfGrid {
    pub fn new(p: &Plane) -> Self {
        CbfGrid {
            cols: p.width / 8,
            flags: vec![false; (p.width / 8) * (p.height / 8)],
        }
    }

    /// Number of coded neighbours (left, top) of the block at pixel (x, y).
    pub fn ctx(&self, x: usize, y: usize) -> usize {
        let (bx, by) = (x / 8, y / 8);
        let left = bx > 0 && self.flags[by * self.cols + bx - 1];
        let top = by > 0 && self.flags[(by - 1) * self.cols + bx];
        left as usize + top as usize
    }

    pub fn set(&mut self, x: usize, y: usize, v: bool) {
        self.flags[(y / 8) * self.cols + x / 8] = v;
    }
}

#[derive(Default)]
pub struct Decoder {}

impl Decoder {
    pub fn new() -> Self {
        Decoder {}
    }

    pub fn decode(&mut self, data: &[u8]) -> Result<Frame, DecodeError> {
        let (hdr, payload) = FrameHeader::parse(data)?;
        let qp = hdr.qp;
        let mut f = Frame::new(hdr.width as usize, hdr.height as usize);
        let mut dec = rc::Decoder::new(payload);
        let mut ctx = Contexts::default();
        let (mut cbf_y, mut cbf_u, mut cbf_v) =
            (CbfGrid::new(&f.y), CbfGrid::new(&f.u), CbfGrid::new(&f.v));

        for mby in 0..f.mb_rows() {
            for mbx in 0..f.mb_cols() {
                for sub in 0..4 {
                    let (x, y) = (mbx * 16 + (sub & 1) * 8, mby * 16 + (sub >> 1) * 8);
                    let nb = Neighbors::of(&f.y, x, y);
                    let m = decode_mode(&mut dec, &mut ctx, false);
                    if !nb.allows(m) {
                        return Err(DecodeError::InvalidMode);
                    }
                    let mut pred = [0u8; 64];
                    predict(m, &nb, &mut pred);
                    decode_residual(&mut dec, &mut ctx, 0, &mut cbf_y, &mut f.y, x, y, qp, &pred)?;
                }
                let (x, y) = (mbx * 8, mby * 8);
                let m = decode_mode(&mut dec, &mut ctx, true);
                for (plane, grid) in [(&mut f.u, &mut cbf_u), (&mut f.v, &mut cbf_v)] {
                    let nb = Neighbors::of(plane, x, y);
                    if !nb.allows(m) {
                        return Err(DecodeError::InvalidMode);
                    }
                    let mut pred = [0u8; 64];
                    predict(m, &nb, &mut pred);
                    decode_residual(&mut dec, &mut ctx, 1, grid, plane, x, y, qp, &pred)?;
                }
            }
        }
        if dec.overrun() {
            return Err(DecodeError::Corrupt);
        }
        Ok(f)
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_residual(
    dec: &mut rc::Decoder,
    ctx: &mut Contexts,
    pc: usize,
    cbf: &mut CbfGrid,
    plane: &mut Plane,
    x: usize,
    y: usize,
    qp: u8,
    pred: &[u8; 64],
) -> Result<(), DecodeError> {
    let mut scan = [0i32; 64];
    let coded =
        decode_block(dec, ctx, pc, cbf.ctx(x, y), &mut scan).map_err(|_| DecodeError::Corrupt)?;
    cbf.set(x, y, coded);
    let mut levels = [0i32; 64];
    for i in 0..64 {
        levels[ZIGZAG[i]] = scan[i];
    }
    let mut out = [0u8; 64];
    reconstruct(coded.then_some(&levels), qp, pred, &mut out);
    plane.put_block8(x, y, &out);
    Ok(())
}
