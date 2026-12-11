//! 8x8 intra prediction from reconstructed neighbours (normative).

use crate::frame::Plane;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Dc = 0,
    Vertical = 1,
    Horizontal = 2,
    Plane = 3,
}

impl Mode {
    pub const ALL: [Mode; 4] = [Mode::Dc, Mode::Vertical, Mode::Horizontal, Mode::Plane];

    pub fn from_index(i: u32) -> Mode {
        Mode::ALL[i as usize & 3]
    }
}

/// Reconstructed pixels around an 8x8 block.
pub struct Neighbors {
    pub top: Option<[u8; 8]>,
    pub left: Option<[u8; 8]>,
    pub topleft: Option<u8>,
}

impl Neighbors {
    pub fn of(p: &Plane, x: usize, y: usize) -> Self {
        let top = (y > 0).then(|| std::array::from_fn(|i| p.at(x + i, y - 1)));
        let left = (x > 0).then(|| std::array::from_fn(|i| p.at(x - 1, y + i)));
        let topleft = (x > 0 && y > 0).then(|| p.at(x - 1, y - 1));
        Neighbors { top, left, topleft }
    }

    pub fn allows(&self, m: Mode) -> bool {
        match m {
            Mode::Dc => true,
            Mode::Vertical => self.top.is_some(),
            Mode::Horizontal => self.left.is_some(),
            Mode::Plane => self.top.is_some() && self.left.is_some(),
        }
    }
}

/// Predict an 8x8 block. `m` must be allowed by `nb`.
pub fn predict(m: Mode, nb: &Neighbors, out: &mut [u8; 64]) {
    match m {
        Mode::Dc => {
            let st = nb.top.map(|t| t.iter().map(|&v| v as u32).sum::<u32>());
            let sl = nb.left.map(|l| l.iter().map(|&v| v as u32).sum::<u32>());
            let dc = match (st, sl) {
                (Some(a), Some(b)) => (a + b + 8) >> 4,
                (Some(a), None) | (None, Some(a)) => (a + 4) >> 3,
                (None, None) => 128,
            } as u8;
            out.fill(dc);
        }
        Mode::Vertical => {
            let t = nb.top.expect("vertical needs top");
            for r in 0..8 {
                out[r * 8..r * 8 + 8].copy_from_slice(&t);
            }
        }
        Mode::Horizontal => {
            let l = nb.left.expect("horizontal needs left");
            for r in 0..8 {
                out[r * 8..r * 8 + 8].fill(l[r]);
            }
        }
        Mode::Plane => {
            // H.264 8x8 chroma plane prediction.
            let t = nb.top.expect("plane needs top");
            let l = nb.left.expect("plane needs left");
            let tl = nb.topleft.expect("plane needs top-left") as i32;
            let tp = |i: i32| if i < 0 { tl } else { t[i as usize] as i32 };
            let lp = |i: i32| if i < 0 { tl } else { l[i as usize] as i32 };
            let mut h = 0;
            let mut v = 0;
            for k in 0..4 {
                h += (k + 1) * (tp(4 + k) - tp(2 - k));
                v += (k + 1) * (lp(4 + k) - lp(2 - k));
            }
            let a = 16 * (l[7] as i32 + t[7] as i32);
            let b = (34 * h + 32) >> 6;
            let c = (34 * v + 32) >> 6;
            for y in 0..8 {
                for x in 0..8 {
                    let p = (a + b * (x - 3) + c * (y - 3) + 16) >> 5;
                    out[(y * 8 + x) as usize] = p.clamp(0, 255) as u8;
                }
            }
        }
    }
}
