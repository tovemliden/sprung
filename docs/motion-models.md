# Non-block and wavelet motion

Question (from the project owner): what if motion were not one straight
shift per block, and what if the motion itself were coded as wavelets?

Today each 16x16 block gets one quarter-pel shift, so the motion field is a
staircase. Alternatives tried, all in the closed-loop ladder
(`crates/sprung-bench/src/bin/ladder.rs`), fast iteration with
`scripts/quick_ladder.py` (30 frames per clip, CIF and 360p clips only,
q = 5, 9, 16, 27, compared with quarter-pel 16x16 blocks, `qpel`):

| set | motion model | motion bits |
|---|---|---|
| `blk8`, `blk4` | block split into 8x8 / 4x4 shifts (H.264-style) | per-block vectors |
| `dense:0:G` | smooth per-pixel field: vectors at nodes every G pixels, bilinear in between, warped prediction; fitted to the current frame | **free** (ceiling) |
| `wav:S:R:G:T` | that field (fitted with smoothness penalty R·q) coded as a 3-level 5/3 wavelet, step S pixels, optionally as the change from the previous field (T) | wavelet coefficients at entropy |
| `mesh:G:R` | that field's nodes coded exactly like block vectors (difference from the median neighbour) | node vectors at entropy |

## Results

BD-rate on PSNR-Y, total bits, negative = fewer bits than `qpel`.

| clip | `blk8` | `blk4` | `dense:0:16` | `dense:0:8` | `wav:0.25:1:16:1` | `wav:0.25:1:8:1` | `wav:0.5:1:8:1` |
|---|---:|---:|---:|---:|---:|---:|---:|
| akiyo_cif | -1% | -0% | -14% | -29% | +51% | +74% | +82% |
| crew_cif | +1% | +2% | +2% | -7% | +15% | +35% | +35% |
| foreman_cif | -3% | -1% | -4% | -22% | +15% | +25% | +34% |
| hall_monitor_cif | -1% | +0% | -0% | -10% | +35% | +53% | +66% |
| news_cif | -4% | -1% | -5% | -29% | +106% | +124% | +157% |
| pedestrian_360p | +0% | +6% | +17% | +1% | +35% | +55% | +56% |
| shields_360p | -3% | -2% | -3% | -9% | +14% | +21% | +32% |
| sintel_360p | +0% | +0% | -27% | -24% | +23% | +144% | +125% |

| clip | `mesh:16:0` | `mesh:16:1` | `mesh:16:4` | `mesh:8` |
|---|---:|---:|---:|---:|
| akiyo_cif | -4% | -6% | -7% | +15% |
| crew_cif | +12% | | | +29% |
| foreman_cif | +5% | +4% | +4% | +12% |
| hall_monitor_cif | +8% | | | +28% |
| news_cif | +8% | | | +13% |
| pedestrian_360p | +28% | | | +42% |
| shields_360p | -0% | -1% | -1% | +6% |
| sintel_360p | +12% | +12% | +10% | +114% |

The model is unoptimized, so encoder times mean only this: fitting a field
costs about 9x the block search, and splitting blocks costs about 3.5x.

Why the free ceiling and the coded mesh differ so much (sintel, per frame):

| | q=5 coef / motion bits | q=27 coef / motion bits |
|---|---|---|
| `qpel` blocks | 43.0k / 8.5k | 3.6k / 9.1k |
| smooth field, free | 43.2k / 0 | 4.1k / 0 |
| same field, nodes coded | 43.2k / 10.0k | 4.1k / 10.9k |

## What this says

1. **A smooth warp predicts no better than block shifts with the same number
   of vectors.** With one vector per 16 pixels, coefficient bits are the same
   or slightly worse. Real motion has sharp edges where objects meet the
   background; smoothing across them costs as much as the staircase does
   inside objects.
2. **Finer motion predicts better, but describing it costs more than it
   saves.** Free 8-pixel fields would save 7–29%; coded, they lose
   6–114%. Smaller blocks (8x8, 4x4) gain at most 4%.
3. **Wavelet coding of the motion field is the most expensive option**
   (+14% to +157%). Quantizing motion coefficients spreads motion error
   over the whole field, and in textured areas a small motion error is a
   large prediction error. Coding the change from the previous field helps
   only a little.
4. **The free ceiling mostly measured free motion, not better prediction.**
   And that points at the real lever: at low rates on moving content, the
   motion description is most of the bitstream (sintel at q=27: 9.1k of
   12.8k bits per frame, 72% including block classes). Making motion cheaper
   matters more than making it finer.

## Next

Spend fewer bits on motion rather than finer motion:
- predict each frame's motion field from the previous frames' fields (motion
  is far more coherent over time than pixels are);
- decoder-side motion estimation: the receiver (which is strong) estimates
  motion from frames it already has, and the sender only corrects it where
  needed.

# Follow-up: cheaper motion

Tested next (`mvp:` sets in the ladder, same quick setup). Each block's
vector is coded against the best of several predictors, plus the index of
the one used, and every predictor is also tried as the vector itself:

* `mvp:none`: the usual spatial median of the neighbouring blocks' vectors
  only, but also tried as the vector. **This is the fair baseline**: the
  older `qpel` search never tried it.
* `col`: the same block's vector in the previous frame.
* `proj`: the previous frame's vectors carried forward one frame at constant
  velocity.
* `tm`: decoder-side motion estimation by template matching: the receiver
  searches the reference frame for the already-decoded 4-pixel strip above
  and left of the block. Costs the receiver a search per block; no bits.

BD-rate vs `mvp:none` (PSNR-Y, total bits; 30 frames, q = 5, 9, 16, 27):

| clip | `qpel` (old search) | `col` | `proj` | `tm` | all three |
|---|---:|---:|---:|---:|---:|
| akiyo_cif | +1% | +0% | +0% | -0% | -0% |
| crew_cif | +3% | -1% | -1% | -1% | -1% |
| foreman_cif | +2% | +0% | +0% | -1% | -1% |
| hall_monitor_cif | +3% | +0% | +0% | -1% | -1% |
| news_cif | +1% | -0% | -0% | -1% | -1% |
| pedestrian_360p | +1% | -0% | -0% | -1% | -1% |
| shields_360p | +2% | -0% | -0% | -0% | -0% |
| sintel_360p | +13% | -6% | -7% | +2% | -7% |

Encoder time relative to `mvp:none`: `col` and `proj` 1.0–1.1x, `tm` 2.1x
(the receiver pays the same search).

## What this says

1. **Correction to the study above:** most of the motion cost it measured
   came from a weak search, not from motion being expensive. Letting the
   search pick the predicted vector exactly cuts total bits by 1–13% (13% on
   sintel). With that fixed, motion vectors are about 5% of all bits in
   this sweep. The sintel low-rate side information also includes the
   model's per-block energy class (about 2.3k bits per frame), which a real
   coder would not send that way.
2. **Motion from history gains 0–1%**, except sintel (animation with steady
   camera motion): −6 to −7%. Cheap (a lookup), so worth keeping as an
   extra predictor candidate.
3. **Decoder-side template matching gains 0–1%** and doubles the search on
   both sides. Not worth it.
4. Since motion is now ~5% of the bits, no motion trick can save much more.
   The remaining gap to x264 is in coding the residual: skipping unchanged
   blocks, transform choice, context-adaptive entropy coding and
   deblocking.

The improved search (`mvp:none`) should be the ladder's baseline from now
on; earlier tables used the weaker `qpel` search, which overstates the gap
to x264 at low rates (most on sintel).
