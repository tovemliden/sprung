//! Forward 8x8 DCT of residual blocks, batched.
//!
//! The basis is sprung's integer transform matrix [`M8`], normalised to be
//! (nearly) orthonormal; see [`basis`].
//!
//! The forward transform only runs in the encoder and does not have to be
//! bit-exact (the decoder only sees quantized coefficients, and the encoder
//! reconstructs with the exact integer inverse). That freedom is what lets the
//! encoder use AMX BF16 matrix multiplies here.
//!
//! Variants:
//! * scalar / AVX2 / AVX-512: separable `C · X · Cᵀ` in f32.
//! * AMX: each block is a 64-vector multiplied by the 64x64 Kronecker matrix
//!   `C ⊗ C`, 16 blocks per tile row. 4x the arithmetic of the separable form,
//!   but AMX has far more MACs per cycle. `AmxPrecise` splits the matrix into
//!   bf16 hi+lo terms for ~f32 accuracy at twice the tile work.

use crate::cpu::{Isa, features};
use std::sync::OnceLock;

pub type Block = [i16; 64];
pub type Coeffs = [f32; 64];

/// Batch forward DCT: `dst[i] = DCT(src[i])`. Lengths must match.
pub type FdctFn = fn(src: &[Block], dst: &mut [Coeffs]);

/// Which implementation to use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FdctImpl {
    Scalar,
    Avx2,
    Avx512,
    /// AMX, single bf16 term per matrix element (~3 significant digits).
    Amx,
    /// AMX, bf16 hi+lo split of the matrix (~5 significant digits).
    AmxPrecise,
}

impl FdctImpl {
    pub const ALL: [FdctImpl; 5] = [
        Self::Scalar,
        Self::Avx2,
        Self::Avx512,
        Self::Amx,
        Self::AmxPrecise,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Avx2 => "avx2",
            Self::Avx512 => "avx512",
            Self::Amx => "amx-bf16",
            Self::AmxPrecise => "amx-bf16x2",
        }
    }

    pub fn isa(self) -> Isa {
        match self {
            Self::Scalar => Isa::Scalar,
            Self::Avx2 => Isa::Avx2,
            Self::Avx512 => Isa::Avx512,
            Self::Amx | Self::AmxPrecise => Isa::Amx,
        }
    }

    pub fn supported(self) -> bool {
        features().has(self.isa())
    }

    /// The function for this implementation. Panics if unsupported.
    pub fn func(self) -> FdctFn {
        assert!(self.supported(), "{self:?} not supported on this CPU");
        match self {
            Self::Scalar => fdct8x8_scalar,
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => x86::fdct8x8_avx2,
            #[cfg(target_arch = "x86_64")]
            Self::Avx512 => x86::fdct8x8_avx512,
            #[cfg(target_arch = "x86_64")]
            Self::Amx => amx::fdct8x8_amx::<1>,
            #[cfg(target_arch = "x86_64")]
            Self::AmxPrecise => amx::fdct8x8_amx::<2>,
            #[allow(unreachable_patterns)]
            _ => unreachable!(),
        }
    }
}

/// sprung's 8x8 integer transform matrix (the HEVC core transform),
/// `M[k][n] ≈ 64·√8 · DCT-II[k][n]`. The decoder's inverse is defined on it,
/// so the encoder's forward transform must use the same basis.
pub const M8: [[i32; 8]; 8] = [
    [64, 64, 64, 64, 64, 64, 64, 64],
    [89, 75, 50, 18, -18, -50, -75, -89],
    [83, 36, -36, -83, -83, -36, 36, 83],
    [75, -18, -89, -50, 50, 89, 18, -75],
    [64, -64, -64, 64, 64, -64, -64, 64],
    [50, -89, 18, 75, -75, -18, 89, -50],
    [36, -83, 83, -36, -36, 83, -83, 36],
    [18, -50, 75, -89, 89, -75, 50, -18],
];

/// Forward basis `C = M8 / (64·√8)`: within ~1% of the orthonormal DCT-II and
/// nearly orthonormal itself.
pub fn basis() -> &'static [[f32; 8]; 8] {
    static C: OnceLock<[[f32; 8]; 8]> = OnceLock::new();
    C.get_or_init(|| {
        let s = 1.0 / (64.0 * 8f64.sqrt());
        std::array::from_fn(|k| std::array::from_fn(|n| (M8[k][n] as f64 * s) as f32))
    })
}

/// Exact reference in f64 (tests only).
pub fn fdct8x8_reference(src: &Block) -> [f64; 64] {
    let c = basis();
    let mut out = [0f64; 64];
    for u in 0..8 {
        for v in 0..8 {
            let mut s = 0f64;
            for i in 0..8 {
                for j in 0..8 {
                    s += c[u][i] as f64 * c[v][j] as f64 * src[i * 8 + j] as f64;
                }
            }
            out[u * 8 + v] = s;
        }
    }
    out
}

pub fn fdct8x8_scalar(src: &[Block], dst: &mut [Coeffs]) {
    assert_eq!(src.len(), dst.len());
    let c = basis();
    for (x, y) in src.iter().zip(dst.iter_mut()) {
        // T = C X
        let mut t = [0f32; 64];
        for k in 0..8 {
            for n in 0..8 {
                let ck = c[k][n];
                for j in 0..8 {
                    t[k * 8 + j] += ck * x[n * 8 + j] as f32;
                }
            }
        }
        // Y = T Cᵀ
        for u in 0..8 {
            for v in 0..8 {
                let mut s = 0f32;
                for m in 0..8 {
                    s += t[u * 8 + m] * c[v][m];
                }
                y[u * 8 + v] = s;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{Block, Coeffs, basis};
    use std::arch::x86_64::*;

    // ---------- AVX2: one block, one ymm per row ----------

    #[inline(always)]
    unsafe fn stage8(c: &[[f32; 8]; 8], r: &[__m256; 8]) -> [__m256; 8] {
        unsafe {
            let mut o = [_mm256_setzero_ps(); 8];
            for k in 0..8 {
                let mut acc = _mm256_mul_ps(_mm256_set1_ps(c[k][0]), r[0]);
                for n in 1..8 {
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(c[k][n]), r[n], acc);
                }
                o[k] = acc;
            }
            o
        }
    }

    #[inline(always)]
    unsafe fn transpose8(r: &[__m256; 8]) -> [__m256; 8] {
        unsafe {
            let t0 = _mm256_unpacklo_ps(r[0], r[1]);
            let t1 = _mm256_unpackhi_ps(r[0], r[1]);
            let t2 = _mm256_unpacklo_ps(r[2], r[3]);
            let t3 = _mm256_unpackhi_ps(r[2], r[3]);
            let t4 = _mm256_unpacklo_ps(r[4], r[5]);
            let t5 = _mm256_unpackhi_ps(r[4], r[5]);
            let t6 = _mm256_unpacklo_ps(r[6], r[7]);
            let t7 = _mm256_unpackhi_ps(r[6], r[7]);
            let u0 = _mm256_shuffle_ps::<0x44>(t0, t2);
            let u1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
            let u2 = _mm256_shuffle_ps::<0x44>(t1, t3);
            let u3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
            let u4 = _mm256_shuffle_ps::<0x44>(t4, t6);
            let u5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
            let u6 = _mm256_shuffle_ps::<0x44>(t5, t7);
            let u7 = _mm256_shuffle_ps::<0xEE>(t5, t7);
            [
                _mm256_permute2f128_ps::<0x20>(u0, u4),
                _mm256_permute2f128_ps::<0x20>(u1, u5),
                _mm256_permute2f128_ps::<0x20>(u2, u6),
                _mm256_permute2f128_ps::<0x20>(u3, u7),
                _mm256_permute2f128_ps::<0x31>(u0, u4),
                _mm256_permute2f128_ps::<0x31>(u1, u5),
                _mm256_permute2f128_ps::<0x31>(u2, u6),
                _mm256_permute2f128_ps::<0x31>(u3, u7),
            ]
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn block_avx2(c: &[[f32; 8]; 8], x: &Block, y: &mut Coeffs) {
        unsafe {
            let mut r = [_mm256_setzero_ps(); 8];
            for n in 0..8 {
                let v = _mm_loadu_si128(x.as_ptr().add(n * 8) as *const __m128i);
                r[n] = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(v));
            }
            // T = C X ; V = C Tᵀ = Yᵀ ; Y = Vᵀ
            let t = stage8(c, &r);
            let v = stage8(c, &transpose8(&t));
            let o = transpose8(&v);
            for k in 0..8 {
                _mm256_storeu_ps(y.as_mut_ptr().add(k * 8), o[k]);
            }
        }
    }

    pub fn fdct8x8_avx2(src: &[Block], dst: &mut [Coeffs]) {
        assert_eq!(src.len(), dst.len());
        assert!(crate::cpu::features().avx2);
        let c = basis();
        for (x, y) in src.iter().zip(dst.iter_mut()) {
            // SAFETY: AVX2+FMA asserted; x and y are full 64-element arrays.
            unsafe { block_avx2(c, x, y) }
        }
    }

    // ---------- AVX-512: two blocks per zmm (one per 256-bit half) ----------

    #[inline(always)]
    unsafe fn stage16(c: &[[f32; 8]; 8], r: &[__m512; 8]) -> [__m512; 8] {
        unsafe {
            let mut o = [_mm512_setzero_ps(); 8];
            for k in 0..8 {
                let mut acc = _mm512_mul_ps(_mm512_set1_ps(c[k][0]), r[0]);
                for n in 1..8 {
                    acc = _mm512_fmadd_ps(_mm512_set1_ps(c[k][n]), r[n], acc);
                }
                o[k] = acc;
            }
            o
        }
    }

    /// 8x8 transpose within each 256-bit half.
    #[inline(always)]
    unsafe fn transpose8x2(r: &[__m512; 8]) -> [__m512; 8] {
        unsafe {
            let t0 = _mm512_unpacklo_ps(r[0], r[1]);
            let t1 = _mm512_unpackhi_ps(r[0], r[1]);
            let t2 = _mm512_unpacklo_ps(r[2], r[3]);
            let t3 = _mm512_unpackhi_ps(r[2], r[3]);
            let t4 = _mm512_unpacklo_ps(r[4], r[5]);
            let t5 = _mm512_unpackhi_ps(r[4], r[5]);
            let t6 = _mm512_unpacklo_ps(r[6], r[7]);
            let t7 = _mm512_unpackhi_ps(r[6], r[7]);
            let u0 = _mm512_shuffle_ps::<0x44>(t0, t2);
            let u1 = _mm512_shuffle_ps::<0xEE>(t0, t2);
            let u2 = _mm512_shuffle_ps::<0x44>(t1, t3);
            let u3 = _mm512_shuffle_ps::<0xEE>(t1, t3);
            let u4 = _mm512_shuffle_ps::<0x44>(t4, t6);
            let u5 = _mm512_shuffle_ps::<0xEE>(t4, t6);
            let u6 = _mm512_shuffle_ps::<0x44>(t5, t7);
            let u7 = _mm512_shuffle_ps::<0xEE>(t5, t7);
            // Per 256-bit half: lo = [a.lo128, b.lo128], hi = [a.hi128, b.hi128].
            let lo = _mm512_setr_epi32(0, 1, 2, 3, 16, 17, 18, 19, 8, 9, 10, 11, 24, 25, 26, 27);
            let hi = _mm512_setr_epi32(4, 5, 6, 7, 20, 21, 22, 23, 12, 13, 14, 15, 28, 29, 30, 31);
            [
                _mm512_permutex2var_ps(u0, lo, u4),
                _mm512_permutex2var_ps(u1, lo, u5),
                _mm512_permutex2var_ps(u2, lo, u6),
                _mm512_permutex2var_ps(u3, lo, u7),
                _mm512_permutex2var_ps(u0, hi, u4),
                _mm512_permutex2var_ps(u1, hi, u5),
                _mm512_permutex2var_ps(u2, hi, u6),
                _mm512_permutex2var_ps(u3, hi, u7),
            ]
        }
    }

    #[target_feature(enable = "avx512f,avx512dq")]
    unsafe fn pair_avx512(
        c: &[[f32; 8]; 8],
        a: &Block,
        b: &Block,
        ya: &mut Coeffs,
        yb: &mut Coeffs,
    ) {
        unsafe {
            let mut r = [_mm512_setzero_ps(); 8];
            for n in 0..8 {
                let va = _mm_loadu_si128(a.as_ptr().add(n * 8) as *const __m128i);
                let vb = _mm_loadu_si128(b.as_ptr().add(n * 8) as *const __m128i);
                r[n] = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm256_set_m128i(vb, va)));
            }
            let t = stage16(c, &r);
            let v = stage16(c, &transpose8x2(&t));
            let o = transpose8x2(&v);
            for k in 0..8 {
                _mm256_storeu_ps(ya.as_mut_ptr().add(k * 8), _mm512_castps512_ps256(o[k]));
                _mm256_storeu_ps(
                    yb.as_mut_ptr().add(k * 8),
                    _mm512_extractf32x8_ps::<1>(o[k]),
                );
            }
        }
    }

    pub fn fdct8x8_avx512(src: &[Block], dst: &mut [Coeffs]) {
        assert_eq!(src.len(), dst.len());
        assert!(crate::cpu::features().avx512);
        let c = basis();
        let n = src.len();
        let mut i = 0;
        while i + 2 <= n {
            let (d0, d1) = dst[i..i + 2].split_at_mut(1);
            // SAFETY: AVX-512 F/DQ asserted; all arrays are 64 elements.
            unsafe { pair_avx512(c, &src[i], &src[i + 1], &mut d0[0], &mut d1[0]) }
            i += 2;
        }
        if i < n {
            // SAFETY: AVX-512 implies AVX2+FMA.
            unsafe { block_avx2(c, &src[i], &mut dst[i]) }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod amx {
    //! AMX-BF16 batched transform. AMX intrinsics are not stable in Rust, so
    //! tile instructions are emitted with inline assembly.

    use super::{Block, Coeffs, basis};
    use std::arch::asm;
    use std::arch::x86_64::*;
    use std::sync::OnceLock;

    /// Blocks per tile row-group.
    const M: usize = 16;
    /// One B tile: 16 rows x 32 bf16 (VNNI pairs) = 1 KiB.
    const TILE_U16: usize = 512;

    #[repr(C, align(64))]
    struct TileCfg([u8; 64]);

    #[repr(C, align(64))]
    struct Aligned<T>(T);

    fn bf16_rne(f: f32) -> u16 {
        let b = f.to_bits();
        ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16
    }

    fn bf16_to_f32(h: u16) -> f32 {
        f32::from_bits((h as u32) << 16)
    }

    /// Packed B operand: [term][k-chunk 0..2][n-chunk 0..4] tiles, where the
    /// logical B is `B[k][n] = (C⊗C)[n][k]` and term 1 is the bf16 residual of
    /// term 0.
    fn packed_b() -> &'static [u16] {
        static B: OnceLock<Box<[u16]>> = OnceLock::new();
        B.get_or_init(|| {
            let c = basis();
            let kron = |n: usize, k: usize| -> f32 { c[n / 8][k / 8] * c[n % 8][k % 8] };
            let mut b = vec![0u16; 2 * 8 * TILE_U16].into_boxed_slice();
            for kc in 0..2 {
                for nc in 0..4 {
                    for r in 0..16 {
                        for col in 0..16 {
                            for e in 0..2 {
                                let k = kc * 32 + 2 * r + e;
                                let n = nc * 16 + col;
                                let v = kron(n, k);
                                let hi = bf16_rne(v);
                                let lo = bf16_rne(v - bf16_to_f32(hi));
                                let off = (kc * 4 + nc) * TILE_U16 + r * 32 + col * 2 + e;
                                b[off] = hi;
                                b[8 * TILE_U16 + off] = lo;
                            }
                        }
                    }
                }
            }
            b
        })
    }

    /// i16 block -> 64 bf16 (round-to-nearest-even; exact for |x| <= 256).
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn to_bf16(x: &Block, out: *mut u16) {
        unsafe {
            for q in 0..4 {
                let v = _mm256_loadu_si256(x.as_ptr().add(q * 16) as *const __m256i);
                let f = _mm512_castps_si512(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(v)));
                let lsb = _mm512_and_si512(_mm512_srli_epi32::<16>(f), _mm512_set1_epi32(1));
                let r = _mm512_add_epi32(_mm512_add_epi32(f, _mm512_set1_epi32(0x7FFF)), lsb);
                let h = _mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(r));
                _mm256_storeu_si256(out.add(q * 16) as *mut __m256i, h);
            }
        }
    }

    macro_rules! dp {
        ($c:literal, $a:literal, $bt:literal, $ptr:expr) => {
            asm!(
                concat!("tileloadd tmm", $bt, ", [{p} + {s}*1]"),
                concat!("tdpbf16ps tmm", $c, ", tmm", $a, ", tmm", $bt),
                p = in(reg) $ptr,
                s = in(reg) 64usize,
                options(nostack),
            )
        };
    }

    macro_rules! store {
        ($c:literal, $ptr:expr) => {
            asm!(
                concat!("tilestored [{p} + {s}*1], tmm", $c),
                p = in(reg) $ptr,
                s = in(reg) 256usize,
                options(nostack),
            )
        };
    }

    /// 16 blocks: `a` = 16 x 64 bf16 (row stride 128 B), `out` = 16 x 64 f32.
    #[inline(always)]
    unsafe fn group<const TERMS: usize>(a: *const u16, b: *const u16, out: *mut f32) {
        unsafe {
            asm!(
                "tilezero tmm0", "tilezero tmm1", "tilezero tmm2", "tilezero tmm3",
                "tileloadd tmm4, [{a} + {s}*1]",
                "tileloadd tmm5, [{a1} + {s}*1]",
                a = in(reg) a,
                a1 = in(reg) a.add(32),
                s = in(reg) 128usize,
                options(nostack),
            );
            for t in 0..TERMS {
                let bt = |kc: usize, nc: usize| b.add(((t * 2 + kc) * 4 + nc) * TILE_U16);
                dp!("0", "4", "6", bt(0, 0));
                dp!("0", "5", "7", bt(1, 0));
                dp!("1", "4", "6", bt(0, 1));
                dp!("1", "5", "7", bt(1, 1));
                dp!("2", "4", "6", bt(0, 2));
                dp!("2", "5", "7", bt(1, 2));
                dp!("3", "4", "6", bt(0, 3));
                dp!("3", "5", "7", bt(1, 3));
            }
            store!("0", out);
            store!("1", out.add(16));
            store!("2", out.add(32));
            store!("3", out.add(48));
        }
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn run<const TERMS: usize>(src: &[Block], dst: &mut [Coeffs]) {
        unsafe {
            let mut cfg = TileCfg([0; 64]);
            cfg.0[0] = 1; // palette 1
            for t in 0..8 {
                cfg.0[16 + 2 * t..18 + 2 * t].copy_from_slice(&64u16.to_le_bytes());
                cfg.0[48 + t] = 16;
            }
            asm!("ldtilecfg [{}]", in(reg) cfg.0.as_ptr(), options(nostack, readonly));

            let b = packed_b().as_ptr();
            let mut abuf = Aligned([0u16; M * 64]);
            let mut tail = Aligned([[0f32; 64]; M]);
            for (sc, dc) in src.chunks(M).zip(dst.chunks_mut(M)) {
                for (i, x) in sc.iter().enumerate() {
                    to_bf16(x, abuf.0.as_mut_ptr().add(i * 64));
                }
                if sc.len() == M {
                    group::<TERMS>(abuf.0.as_ptr(), b, dc.as_mut_ptr() as *mut f32);
                } else {
                    abuf.0[sc.len() * 64..].fill(0);
                    group::<TERMS>(abuf.0.as_ptr(), b, tail.0.as_mut_ptr() as *mut f32);
                    dc.copy_from_slice(&tail.0[..sc.len()]);
                }
            }
            asm!("tilerelease", options(nostack, nomem));
        }
    }

    pub fn fdct8x8_amx<const TERMS: usize>(src: &[Block], dst: &mut [Coeffs]) {
        assert_eq!(src.len(), dst.len());
        assert!(crate::cpu::features().amx);
        // SAFETY: AMX (and AVX-512) support and OS tile permission asserted;
        // all pointers come from correctly sized arrays.
        unsafe { run::<TERMS>(src, dst) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::Rng;

    fn max_err(imp: FdctImpl, src: &[Block]) -> f64 {
        let mut dst = vec![[0f32; 64]; src.len()];
        imp.func()(src, &mut dst);
        let mut e = 0f64;
        for (x, y) in src.iter().zip(&dst) {
            let r = fdct8x8_reference(x);
            for i in 0..64 {
                e = e.max((y[i] as f64 - r[i]).abs());
            }
        }
        e
    }

    #[test]
    fn all_impls_match_reference() {
        let mut rng = Rng(42);
        // 37 blocks: exercises the 2-block pairing and the AMX 16-block tail.
        let src: Vec<Block> = (0..37)
            .map(|_| std::array::from_fn(|_| rng.u8() as i16 - rng.u8() as i16))
            .collect();
        for imp in FdctImpl::ALL {
            if !imp.supported() {
                continue;
            }
            let e = max_err(imp, &src);
            // Coefficients reach ~2000; bf16 matrix rounding gives a few units.
            let tol = match imp {
                FdctImpl::Amx => 8.0,
                FdctImpl::AmxPrecise => 0.1,
                _ => 0.01,
            };
            assert!(e < tol, "{imp:?}: max abs error {e}");
        }
    }
}
