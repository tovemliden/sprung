//! 8-bit 4:2:0 frames with planes padded to whole macroblocks.

/// One image plane. `data` holds `stride * height` bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plane {
    pub width: usize,
    pub height: usize,
    pub stride: usize,
    pub data: Vec<u8>,
}

impl Plane {
    pub fn new(width: usize, height: usize) -> Self {
        Plane {
            width,
            height,
            stride: width,
            data: vec![0; width * height],
        }
    }

    #[inline]
    pub fn at(&self, x: usize, y: usize) -> u8 {
        self.data[y * self.stride + x]
    }

    /// Copy the 8x8 block at (x, y).
    pub fn block8(&self, x: usize, y: usize) -> [u8; 64] {
        let mut b = [0u8; 64];
        for r in 0..8 {
            let o = (y + r) * self.stride + x;
            b[r * 8..r * 8 + 8].copy_from_slice(&self.data[o..o + 8]);
        }
        b
    }

    /// Write an 8x8 block at (x, y).
    pub fn put_block8(&mut self, x: usize, y: usize, b: &[u8; 64]) {
        for r in 0..8 {
            let o = (y + r) * self.stride + x;
            self.data[o..o + 8].copy_from_slice(&b[r * 8..r * 8 + 8]);
        }
    }

    /// Fill this (padded) plane from a tightly packed `vw x vh` source,
    /// replicating the last column/row into the padding.
    fn fill_padded(&mut self, src: &[u8], vw: usize, vh: usize) {
        for y in 0..self.height {
            let sy = y.min(vh - 1);
            let srow = &src[sy * vw..sy * vw + vw];
            let drow = &mut self.data[y * self.stride..y * self.stride + self.width];
            drow[..vw].copy_from_slice(srow);
            let last = srow[vw - 1];
            drow[vw..].fill(last);
        }
    }

    fn copy_visible(&self, vw: usize, vh: usize, out: &mut Vec<u8>) {
        for y in 0..vh {
            out.extend_from_slice(&self.data[y * self.stride..y * self.stride + vw]);
        }
    }
}

/// A frame. `width`/`height` are the visible size; planes are padded up to
/// multiples of 16 (luma) and 8 (chroma).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub width: usize,
    pub height: usize,
    pub y: Plane,
    pub u: Plane,
    pub v: Plane,
}

impl Frame {
    pub fn new(width: usize, height: usize) -> Self {
        assert!(width > 0 && height > 0 && width <= 65535 && height <= 65535);
        let pw = width.div_ceil(16) * 16;
        let ph = height.div_ceil(16) * 16;
        Frame {
            width,
            height,
            y: Plane::new(pw, ph),
            u: Plane::new(pw / 2, ph / 2),
            v: Plane::new(pw / 2, ph / 2),
        }
    }

    /// Visible chroma size.
    pub fn chroma_size(&self) -> (usize, usize) {
        (self.width.div_ceil(2), self.height.div_ceil(2))
    }

    /// Size in bytes of a packed I420 image of this size.
    pub fn i420_len(width: usize, height: usize) -> usize {
        width * height + 2 * width.div_ceil(2) * height.div_ceil(2)
    }

    /// Build from a packed I420 (planar Y, U, V) buffer.
    pub fn from_i420(width: usize, height: usize, data: &[u8]) -> Self {
        assert_eq!(
            data.len(),
            Self::i420_len(width, height),
            "I420 buffer size"
        );
        let mut f = Frame::new(width, height);
        let (cw, ch) = f.chroma_size();
        let (ys, rest) = data.split_at(width * height);
        let (us, vs) = rest.split_at(cw * ch);
        f.y.fill_padded(ys, width, height);
        f.u.fill_padded(us, cw, ch);
        f.v.fill_padded(vs, cw, ch);
        f
    }

    /// Packed I420 of the visible area.
    pub fn to_i420(&self) -> Vec<u8> {
        let (cw, ch) = self.chroma_size();
        let mut out = Vec::with_capacity(Self::i420_len(self.width, self.height));
        self.y.copy_visible(self.width, self.height, &mut out);
        self.u.copy_visible(cw, ch, &mut out);
        self.v.copy_visible(cw, ch, &mut out);
        out
    }

    pub fn mb_cols(&self) -> usize {
        self.y.width / 16
    }

    pub fn mb_rows(&self) -> usize {
        self.y.height / 16
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn i420_roundtrip_odd_size() {
        let (w, h) = (33, 17);
        let data: Vec<u8> = (0..Frame::i420_len(w, h)).map(|i| (i * 7) as u8).collect();
        let f = Frame::from_i420(w, h, &data);
        assert_eq!((f.y.width, f.y.height, f.u.width), (48, 32, 24));
        assert_eq!(f.to_i420(), data);
        // Padding replicates the edge.
        assert_eq!(f.y.at(47, 31), f.y.at(32, 16));
    }
}
