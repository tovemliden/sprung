# Phase 1a results: intra-only codec v0

Measured 2026-12-11, same machine as [phase 0](phase0-results.md). 60 frames
per clip, every frame coded as an intra frame, single thread.

Reproduce: `scripts/compare_intra.py media/foreman_cif.y4m media/akiyo_cif.y4m media/shields_360p.y4m`

## What v0 contains

* 8x8 blocks only (luma 4 per macroblock, one 8x8 per chroma plane), 4 intra
  modes (DC, vertical, horizontal, plane), chosen by SATD.
* Integer 8x8 transform (HEVC core matrix, exact integer inverse), H.264-like
  QP scale, deadzone quantizer (rounding 1/3).
* Adaptive binary range coder (LZMA-style) with CABAC-like contexts:
  coded-block flag, last position, per-position significance, >1/>2 flags,
  Exp-Golomb remainder.
* No deblocking, no RDO, no trellis, no 4x4/16x16 blocks.
* Decoder output is checked bit-exact against the encoder's reconstruction on
  every frame.

## Rate-distortion vs x264 all-intra (`-g 1 -tune psnr`, same QPs)

BD-rate = average bitrate difference at equal PSNR-Y; **positive means sprung
needs more bits**. fps = encode speed, mean over the four QPs (x264 fps
includes ffmpeg's y4m parsing).

| clip | encoder | QP 22..37: kbit/s @ PSNR-Y | mean fps | BD-rate of sprung vs this |
|---|---|---|---:|---:|
| foreman_cif | sprung | 4428@41.4, 2630@37.8, 1486@34.6, 845@31.6 | 543 | |
| foreman_cif | x264 ultrafast | 6448@43.7, 4076@39.6, 2568@36.2, 1610@33.1 | 765 | -20.1% |
| foreman_cif | x264 veryfast | 5185@43.7, 2984@40.0, 1705@36.9, 986@34.0 | 445 | +28.4% |
| foreman_cif | x264 medium | 5097@44.0, 2953@40.2, 1660@37.0, 949@34.0 | 240 | +34.7% |
| akiyo_cif | sprung | 2419@44.0, 1559@40.8, 982@37.5, 610@34.2 | 650 | |
| akiyo_cif | x264 ultrafast | 3813@45.4, 2465@42.0, 1621@38.8, 1054@35.6 | 925 | -26.5% |
| akiyo_cif | x264 veryfast | 3022@45.6, 1826@42.7, 1160@39.8, 739@36.7 | 505 | +14.5% |
| akiyo_cif | x264 medium | 2874@45.8, 1798@43.1, 1125@40.0, 715@36.8 | 299 | +21.6% |
| shields_360p | sprung | 17470@40.4, 11123@36.3, 6473@32.4, 3376@28.8 | 179 | |
| shields_360p | x264 ultrafast | 22981@43.1, 15370@38.6, 10041@34.7, 6258@30.9 | 499 | -9.6% |
| shields_360p | x264 veryfast | 20734@43.1, 13418@38.7, 8466@34.9, 5098@31.2 | 173 | +9.3% |
| shields_360p | x264 medium | 20490@43.6, 13560@39.3, 8494@35.3, 5016@31.4 | 79 | +14.5% |

## Reading

* Already **10–27% fewer bits than x264 `ultrafast`** (which uses CAVLC and
  no 8x8 transform) and **9–28% more than `veryfast`**.
* Encode speed is in `veryfast`'s range even though only the forward DCT is
  SIMD; prediction, SATD, quantization, inverse transform and the range coder
  are plain scalar Rust. That leaves a lot of room on the speed side.
* The gap to `veryfast` comes from tools v0 does not have yet. In likely order
  of payoff (each to be measured, not assumed): smaller transform blocks
  (4x4) for detailed areas, RD-based mode decision, more intra directions,
  deblocking (mostly a visual win, also PSNR at high QP), and better
  significance contexts.

Intra coding matters most for keyframes and scene cuts; in a live stream most
frames will be P-frames, so the next big step is inter prediction (phase 1b),
measured against x264 with normal GOPs.
