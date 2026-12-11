# Phase 0 results

Measured 2026-12-11 on a cloud VM: Intel Xeon (Sapphire Rapids class) @ 2.3 GHz,
4 vCPUs, AVX-512 (F/BW/VL/DQ/VNNI/VBMI/IFMA/BF16/FP16) + AMX (TILE/INT8/BF16).
Rust 1.97, ffmpeg 6.1.1. Shared VM: expect ±15% run-to-run noise.

Reproduce:

```sh
cargo run --release -p sprung-bench        # kernels
scripts/baseline.sh                          # reference encoders (needs media/, see below)
```

Test clips (Xiph derf collection, not committed): `akiyo_cif`, `foreman_cif`
(352x288, 300 frames) and the first 90 frames of `720p50_shields_ter`
downscaled to 640x360 (`shields_360p`).

## Kernels (single thread)

"% of one core per 360p30 stream" = time to run the kernel over one 640x360
frame × 30 fps.

### SAD 16x16 (full search +-8: 289 candidates per macroblock)
| isa | ns/SAD | Gpix/s | full-search ms per 360p frame | % of one core per 360p30 stream |
|---|---:|---:|---:|---:|
| scalar (1 MB/call) | 14.79 | 17.3 | 3.93 | 11.8% |
| avx2 (1 MB/call) | 7.82 | 32.8 | 2.08 | 6.2% |
| avx512 (1 MB/call) | 9.06 | 28.2 | 2.41 | 7.2% |
| scalar (4 MBs/call) | 14.97 | 17.1 | 3.98 | 11.9% |
| avx2 (4 MBs/call) | 4.36 | 58.7 | 1.16 | 3.5% |
| avx512 (4 MBs/call) | 3.89 | 65.8 | 1.03 | 3.1% |

### Forward 8x8 DCT, batch of 256 blocks (L1/L2-resident: compute-bound)
| impl | ns/block | Mblocks/s | max abs err | ms per 360p frame | % of one core per 360p30 stream |
|---|---:|---:|---:|---:|---:|
| scalar | 116.30 | 8.6 | 0.000 | 0.628 | 1.88% |
| avx2 | 28.81 | 34.7 | 0.000 | 0.156 | 0.47% |
| avx512 | 28.98 | 34.5 | 0.000 | 0.157 | 0.47% |
| amx-bf16 | 17.86 | 56.0 | 0.506 | 0.096 | 0.29% |
| amx-bf16x2 | 24.87 | 40.2 | 0.001 | 0.134 | 0.40% |

### Forward 8x8 DCT, batch of 5400 blocks (one whole 360p 4:2:0 frame: memory-bound)
| impl | ns/block | Mblocks/s | max abs err | ms per 360p frame | % of one core per 360p30 stream |
|---|---:|---:|---:|---:|---:|
| scalar | 115.46 | 8.7 | 0.000 | 0.623 | 1.87% |
| avx2 | 29.10 | 34.4 | 0.000 | 0.157 | 0.47% |
| avx512 | 32.44 | 30.8 | 0.000 | 0.175 | 0.53% |
| amx-bf16 | 28.53 | 35.1 | 0.565 | 0.154 | 0.46% |
| amx-bf16x2 | 38.63 | 25.9 | 0.001 | 0.209 | 0.63% |

Notes:

* AMX has no SAD instruction; motion search is AVX-512's job.
* Per-block AVX-512 SAD loses to AVX2: gathering 4 rows of 16 bytes into a zmm
  costs shuffles on the same port as `vpsadbw`. Processing 4 horizontally
  adjacent macroblocks against the same candidate (one 64-byte load per row)
  fixes that. Motion search should be organized around that layout.
* DCT: AVX-512 (2 blocks per zmm) ties AVX2 here; it is limited by the
  transposes, not by FMAs. AMX multiplies 16 blocks at a time by the 64x64
  Kronecker matrix `C⊗C`. `amx-bf16` has max error ≈ 0.5 on coefficients up to
  ~2000 (irrelevant after quantization at practical QPs); `amx-bf16x2` splits
  the matrix into bf16 hi+lo terms for ~f32 accuracy.
* With a whole frame per batch (~2 MB in + out), every SIMD variant is limited
  by memory bandwidth. A real encoder fuses transform and quantization and stays
  cache-resident.

## Reference encoders (single thread, CRF 23 / x265 CRF 28, zerolatency)

| clip | encoder | preset | fps (1 thread) | kbit/s @30fps | PSNR-Y dB |
|---|---|---|---:|---:|---:|
| akiyo_cif | x264 | ultrafast | 1687 | 505 | 43.83 |
| akiyo_cif | x264 | veryfast | 968 | 178 | 42.55 |
| akiyo_cif | x264 | medium | 430 | 173 | 42.82 |
| akiyo_cif | x265 | ultrafast | 513 | 141 | 39.60 |
| foreman_cif | x264 | ultrafast | 1308 | 1602 | 36.81 |
| foreman_cif | x264 | veryfast | 588 | 484 | 35.71 |
| foreman_cif | x264 | medium | 188 | 471 | 36.22 |
| foreman_cif | x265 | ultrafast | 280 | 329 | 33.48 |
| shields_360p | x264 | ultrafast | 563 | 3503 | 34.84 |
| shields_360p | x264 | veryfast | 328 | 833 | 33.22 |
| shields_360p | x264 | medium | 113 | 787 | 33.82 |
| shields_360p | x265 | ultrafast | 150 | 527 | 30.11 |

fps includes y4m parsing by ffmpeg (negligible). x264 `veryfast` at 360p ≈ 330
fps ≈ 9% of one core per 30 fps stream; `ultrafast` is ~1.7x faster but needs
~4x the bitrate on the high-motion clip. Our milestone A target: `veryfast`-
class compression (within 1.5x) at ≥ 1,000 fps per 360p stream.

## Conclusions for the format choice

1. **AMX does not decide the format.** Transforms cost < 0.5% of a core per
   stream even without AMX. AMX is a useful encoder-side accelerator (forward
   transform, batched analysis across streams) but must never be needed to
   decode.
2. **AVX-512 decides how the encoder is structured**, not which bitstream to
   use: data layout (64-pixel strips) matters more than the ISA.
3. Motion search and entropy coding are the real budget. The format should
   prefer tools with cheap, vectorizable encoder decisions, which argues for a
   custom bitstream with a small toolset (see DESIGN.md).
