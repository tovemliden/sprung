//! Low-level kernels for the sprung encoder.
//!
//! Each kernel has a portable scalar implementation plus optional x86 fast
//! paths (AVX2, AVX-512, AMX) chosen at runtime via [`cpu::features`].

// Index loops mirror the math in the SIMD kernels; keep them.
#![allow(clippy::needless_range_loop)]

pub mod cpu;
pub mod dct;
pub mod sad;

#[cfg(test)]
pub(crate) mod testutil {
    /// Tiny deterministic xorshift RNG for tests.
    pub struct Rng(pub u64);
    impl Rng {
        pub fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        pub fn u8(&mut self) -> u8 {
            (self.next() >> 32) as u8
        }
    }
}
