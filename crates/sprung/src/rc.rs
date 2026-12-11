//! Adaptive binary range coder (LZMA style: 11-bit probabilities, shift-5
//! adaptation, carry propagation through a cached byte).
//!
//! This is the normative entropy coder of bitstream v0. The decoder must
//! mirror the encoder's sequence of `bit`/`direct` calls exactly.

/// Probability that the next bit is 0, in units of 1/2048.
pub type Prob = u16;
pub const PROB_INIT: Prob = 1024;
const PROB_BITS: u32 = 11;
const ADAPT: u32 = 5;
const TOP: u32 = 1 << 24;

pub struct Encoder {
    low: u64,
    range: u32,
    cache: u8,
    cache_size: u64,
    out: Vec<u8>,
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Encoder {
    pub fn new() -> Self {
        Encoder {
            low: 0,
            range: u32::MAX,
            cache: 0,
            cache_size: 1,
            out: Vec::new(),
        }
    }

    fn shift_low(&mut self) {
        if (self.low as u32) < 0xFF00_0000 || (self.low >> 32) != 0 {
            let carry = (self.low >> 32) as u8;
            let mut temp = self.cache;
            loop {
                self.out.push(temp.wrapping_add(carry));
                temp = 0xFF;
                self.cache_size -= 1;
                if self.cache_size == 0 {
                    break;
                }
            }
            self.cache = (self.low >> 24) as u8;
        }
        self.cache_size += 1;
        self.low = (self.low & 0x00FF_FFFF) << 8;
    }

    #[inline]
    pub fn bit(&mut self, p: &mut Prob, bit: bool) {
        let bound = (self.range >> PROB_BITS) * *p as u32;
        if !bit {
            self.range = bound;
            *p += ((1 << PROB_BITS) - *p) >> ADAPT;
        } else {
            self.low += bound as u64;
            self.range -= bound;
            *p -= *p >> ADAPT;
        }
        while self.range < TOP {
            self.range <<= 8;
            self.shift_low();
        }
    }

    /// `n` (<= 24) equiprobable bits of `v`, MSB first.
    pub fn direct(&mut self, v: u32, n: u32) {
        for i in (0..n).rev() {
            self.range >>= 1;
            if (v >> i) & 1 != 0 {
                self.low += self.range as u64;
            }
            while self.range < TOP {
                self.range <<= 8;
                self.shift_low();
            }
        }
    }

    pub fn finish(mut self) -> Vec<u8> {
        for _ in 0..5 {
            self.shift_low();
        }
        self.out
    }
}

pub struct Decoder<'a> {
    data: &'a [u8],
    pos: usize,
    range: u32,
    code: u32,
}

impl<'a> Decoder<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        let mut d = Decoder {
            data,
            pos: 0,
            range: u32::MAX,
            code: 0,
        };
        for _ in 0..5 {
            d.code = (d.code << 8) | d.byte() as u32;
        }
        d
    }

    /// Next input byte; past the end reads as 0 (truncation is detected by
    /// the caller's consistency checks, never by a panic).
    #[inline]
    fn byte(&mut self) -> u8 {
        let b = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        b
    }

    /// True if the decoder has read past the end of its input.
    pub fn overrun(&self) -> bool {
        self.pos > self.data.len()
    }

    #[inline]
    pub fn bit(&mut self, p: &mut Prob) -> bool {
        let bound = (self.range >> PROB_BITS) * *p as u32;
        let bit = if self.code < bound {
            self.range = bound;
            *p += ((1 << PROB_BITS) - *p) >> ADAPT;
            false
        } else {
            self.code -= bound;
            self.range -= bound;
            *p -= *p >> ADAPT;
            true
        };
        while self.range < TOP {
            self.range <<= 8;
            self.code = (self.code << 8) | self.byte() as u32;
        }
        bit
    }

    pub fn direct(&mut self, n: u32) -> u32 {
        let mut v = 0;
        for _ in 0..n {
            self.range >>= 1;
            let b = self.code >= self.range;
            if b {
                self.code -= self.range;
            }
            v = (v << 1) | b as u32;
            while self.range < TOP {
                self.range <<= 8;
                self.code = (self.code << 8) | self.byte() as u32;
            }
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_mixed() {
        let mut x = 12345u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        // (kind, value): skewed adaptive bits in 4 contexts, plus direct bits.
        let ops: Vec<(u8, u32)> = (0..200_000)
            .map(|_| {
                let r = next();
                if r % 7 == 0 {
                    (4, (r >> 8) as u32 & 0xFFF)
                } else {
                    let ctx = (r % 4) as u8;
                    (ctx, ((r >> 20) % 10 < ctx as u64 * 3) as u32)
                }
            })
            .collect();
        let mut enc = Encoder::new();
        let mut p = [PROB_INIT; 4];
        for &(k, v) in &ops {
            if k == 4 {
                enc.direct(v, 12)
            } else {
                enc.bit(&mut p[k as usize], v != 0)
            }
        }
        let bytes = enc.finish();
        let mut dec = Decoder::new(&bytes);
        let mut p = [PROB_INIT; 4];
        for &(k, v) in &ops {
            let got = if k == 4 {
                dec.direct(12)
            } else {
                dec.bit(&mut p[k as usize]) as u32
            };
            assert_eq!(got, v);
        }
        assert!(!dec.overrun());
    }
}
