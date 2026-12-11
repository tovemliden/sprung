//! Sum of absolute differences on 16x16 luma blocks: the core of motion search.
//!
//! AMX has no SAD instruction, so this kernel tops out at AVX-512 (`vpsadbw`).

use crate::cpu::{Isa, features};

/// SAD of two 16x16 blocks given as (slice, stride) with row 0 at index 0.
pub type Sad16Fn = fn(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize) -> u32;

#[inline]
fn check(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize) {
    assert!(a_stride >= 16 && b_stride >= 16);
    assert!(a.len() >= 15 * a_stride + 16, "block a out of bounds");
    assert!(b.len() >= 15 * b_stride + 16, "block b out of bounds");
}

pub fn sad16x16_scalar(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize) -> u32 {
    check(a, a_stride, b, b_stride);
    let mut s = 0u32;
    for y in 0..16 {
        let ra = &a[y * a_stride..y * a_stride + 16];
        let rb = &b[y * b_stride..y * b_stride + 16];
        for x in 0..16 {
            s += ra[x].abs_diff(rb[x]) as u32;
        }
    }
    s
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub unsafe fn sad16x16_avx2(a: *const u8, sa: usize, b: *const u8, sb: usize) -> u32 {
        unsafe {
            let mut acc = _mm256_setzero_si256();
            for y in (0..16).step_by(2) {
                let va = _mm256_loadu2_m128i(
                    a.add((y + 1) * sa) as *const __m128i,
                    a.add(y * sa) as *const __m128i,
                );
                let vb = _mm256_loadu2_m128i(
                    b.add((y + 1) * sb) as *const __m128i,
                    b.add(y * sb) as *const __m128i,
                );
                acc = _mm256_add_epi64(acc, _mm256_sad_epu8(va, vb));
            }
            let s = _mm_add_epi64(
                _mm256_castsi256_si128(acc),
                _mm256_extracti128_si256(acc, 1),
            );
            (_mm_cvtsi128_si64(s) + _mm_extract_epi64(s, 1)) as u32
        }
    }

    #[inline(always)]
    unsafe fn load4(p: *const u8, s: usize) -> __m512i {
        unsafe {
            let v = _mm512_castsi128_si512(_mm_loadu_si128(p as *const __m128i));
            let v = _mm512_inserti32x4(v, _mm_loadu_si128(p.add(s) as *const __m128i), 1);
            let v = _mm512_inserti32x4(v, _mm_loadu_si128(p.add(2 * s) as *const __m128i), 2);
            _mm512_inserti32x4(v, _mm_loadu_si128(p.add(3 * s) as *const __m128i), 3)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn sad16x16_avx512(a: *const u8, sa: usize, b: *const u8, sb: usize) -> u32 {
        unsafe {
            let mut acc = _mm512_setzero_si512();
            for y in (0..16).step_by(4) {
                let va = load4(a.add(y * sa), sa);
                let vb = load4(b.add(y * sb), sb);
                acc = _mm512_add_epi64(acc, _mm512_sad_epu8(va, vb));
            }
            _mm512_reduce_add_epi64(acc) as u32
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn sad16x16_x4_avx2(a: *const u8, sa: usize, b: *const u8, sb: usize) -> [u32; 4] {
        unsafe {
            let (mut lo, mut hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            for y in 0..16 {
                let (pa, pb) = (a.add(y * sa), b.add(y * sb));
                let a0 = _mm256_loadu_si256(pa as *const __m256i);
                let a1 = _mm256_loadu_si256(pa.add(32) as *const __m256i);
                let b0 = _mm256_loadu_si256(pb as *const __m256i);
                let b1 = _mm256_loadu_si256(pb.add(32) as *const __m256i);
                lo = _mm256_add_epi64(lo, _mm256_sad_epu8(a0, b0));
                hi = _mm256_add_epi64(hi, _mm256_sad_epu8(a1, b1));
            }
            let mut q = [0u64; 8];
            _mm256_storeu_si256(q.as_mut_ptr() as *mut __m256i, lo);
            _mm256_storeu_si256(q.as_mut_ptr().add(4) as *mut __m256i, hi);
            std::array::from_fn(|i| (q[2 * i] + q[2 * i + 1]) as u32)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn sad16x16_x4_avx512(a: *const u8, sa: usize, b: *const u8, sb: usize) -> [u32; 4] {
        unsafe {
            let mut acc = _mm512_setzero_si512();
            for y in 0..16 {
                let va = _mm512_loadu_si512(a.add(y * sa) as *const _);
                let vb = _mm512_loadu_si512(b.add(y * sb) as *const _);
                acc = _mm512_add_epi64(acc, _mm512_sad_epu8(va, vb));
            }
            let mut q = [0u64; 8];
            _mm512_storeu_si512(q.as_mut_ptr() as *mut _, acc);
            std::array::from_fn(|i| (q[2 * i] + q[2 * i + 1]) as u32)
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub fn sad16x16_avx2(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize) -> u32 {
    check(a, a_stride, b, b_stride);
    assert!(features().avx2);
    // SAFETY: bounds checked above, AVX2 presence asserted.
    unsafe { x86::sad16x16_avx2(a.as_ptr(), a_stride, b.as_ptr(), b_stride) }
}

#[cfg(target_arch = "x86_64")]
pub fn sad16x16_avx512(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize) -> u32 {
    check(a, a_stride, b, b_stride);
    assert!(features().avx512);
    // SAFETY: bounds checked above, AVX-512 presence asserted.
    unsafe { x86::sad16x16_avx512(a.as_ptr(), a_stride, b.as_ptr(), b_stride) }
}

/// SADs of four horizontally adjacent 16x16 blocks (a 64x16 strip) against
/// the strip at the same displacement in `b`: one motion-vector candidate for
/// four macroblocks at once. This is the shape AVX-512 is good at: one 64-byte
/// load per row, no shuffles.
pub type Sad16x4Fn = fn(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize) -> [u32; 4];

#[inline]
fn check64(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize) {
    assert!(a_stride >= 64 && b_stride >= 64);
    assert!(a.len() >= 15 * a_stride + 64, "strip a out of bounds");
    assert!(b.len() >= 15 * b_stride + 64, "strip b out of bounds");
}

pub fn sad16x16_x4_scalar(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize) -> [u32; 4] {
    check64(a, a_stride, b, b_stride);
    std::array::from_fn(|i| sad16x16_scalar(&a[16 * i..], a_stride, &b[16 * i..], b_stride))
}

#[cfg(target_arch = "x86_64")]
pub fn sad16x16_x4_avx2(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize) -> [u32; 4] {
    check64(a, a_stride, b, b_stride);
    assert!(features().avx2);
    // SAFETY: bounds checked above, AVX2 presence asserted.
    unsafe { x86::sad16x16_x4_avx2(a.as_ptr(), a_stride, b.as_ptr(), b_stride) }
}

#[cfg(target_arch = "x86_64")]
pub fn sad16x16_x4_avx512(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize) -> [u32; 4] {
    check64(a, a_stride, b, b_stride);
    assert!(features().avx512);
    // SAFETY: bounds checked above, AVX-512 presence asserted.
    unsafe { x86::sad16x16_x4_avx512(a.as_ptr(), a_stride, b.as_ptr(), b_stride) }
}

/// The 4-wide SAD kernel for `isa`, falling back to the best lower level.
pub fn sad16x16_x4_for(isa: Isa) -> Sad16x4Fn {
    let f = features();
    #[cfg(target_arch = "x86_64")]
    {
        if isa >= Isa::Avx512 && f.avx512 {
            return sad16x16_x4_avx512;
        }
        if isa >= Isa::Avx2 && f.avx2 {
            return sad16x16_x4_avx2;
        }
    }
    let _ = (isa, f);
    sad16x16_x4_scalar
}

/// The SAD kernel for `isa`, falling back to the best lower level.
pub fn sad16x16_for(isa: Isa) -> Sad16Fn {
    let f = features();
    #[cfg(target_arch = "x86_64")]
    {
        if isa >= Isa::Avx512 && f.avx512 {
            return sad16x16_avx512;
        }
        if isa >= Isa::Avx2 && f.avx2 {
            return sad16x16_avx2;
        }
    }
    let _ = (isa, f);
    sad16x16_scalar
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::Rng;

    #[test]
    fn simd_matches_scalar() {
        let mut rng = Rng(7);
        let (sa, sb) = (37, 53);
        let a: Vec<u8> = (0..sa * 16).map(|_| rng.u8()).collect();
        let b: Vec<u8> = (0..sb * 16).map(|_| rng.u8()).collect();
        let want = sad16x16_scalar(&a, sa, &b, sb);
        for isa in features().available() {
            assert_eq!(sad16x16_for(isa)(&a, sa, &b, sb), want, "{isa:?}");
        }
        // Extremes.
        let z = [0u8; 16 * 16];
        let m = [255u8; 16 * 16];
        for isa in features().available() {
            assert_eq!(sad16x16_for(isa)(&z, 16, &m, 16), 255 * 256, "{isa:?}");
        }
    }

    #[test]
    fn x4_matches_scalar() {
        let mut rng = Rng(9);
        let (sa, sb) = (71, 97);
        let a: Vec<u8> = (0..sa * 16).map(|_| rng.u8()).collect();
        let b: Vec<u8> = (0..sb * 16).map(|_| rng.u8()).collect();
        let want = sad16x16_x4_scalar(&a, sa, &b, sb);
        for (i, w) in want.iter().enumerate() {
            assert_eq!(*w, sad16x16_scalar(&a[16 * i..], sa, &b[16 * i..], sb));
        }
        for isa in features().available() {
            assert_eq!(sad16x16_x4_for(isa)(&a, sa, &b, sb), want, "{isa:?}");
        }
    }
}
