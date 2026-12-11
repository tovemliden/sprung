# Predicting from a series of past frames

Question (from the project owner): instead of coding the difference between
the new frame and the previous one, use **several** past frames, known to
both sender and receiver, to predict the next one, and code only what that
prediction misses. Is a causal 3D (space + time) DCT, or any other
predictor over the series, worth it?

## Theory

Given the decoded history, the fewest bits any method can spend is set by
what the history cannot explain about the new frame (the conditional
entropy). Copying the previous frame, extrapolating a trend, averaging past
frames, and a 3D DCT whose older frames are already known are all special
cases of one thing: a predictor from the history. So the question becomes
"how good can a predictor from the history get?", and that can be measured,
including a cheating ceiling.

## What was measured

Added to the closed-loop ladder (`crates/sprung-bench/src/bin/ladder.rs`,
`scripts/ladder_study.py --series media/set/*.y4m`). The decoder knows every
past frame's motion vectors, so from a block's coded vector it follows the
block's path back through frames t-1, t-2, t-3 (and t-4) **with no extra
bits**. With x1, x2, x3 the samples along that path, each predictor is
`w1·x1 + w2·x2 + w3·x3`, chosen per 16x16 block against plain copy (x1):

| set | predictor | extra bits |
|---|---|---|
| `avg` | (x1 + x2) / 2: average away noise | mode only |
| `extrap` | 2·x1 − x2: continue the trend (= causal 3-frame temporal DCT) | mode only |
| `dct3d` | causal 4-frame temporal DCT: the x0 that leaves the least energy in the two highest temporal frequencies | mode only |
| `series` | any of the three above | mode only |
| `back` | weights fitted per block on the **decoded history only** (predict x1 from x2..x4), so the receiver can repeat the fit | mode only |
| `lsq` | best-fit weights for the current block, quantized to 1/32 and sent | mode + weights |
| `oracle` | best-fit weights, free (cheating): ceiling for 3-frame linear prediction along the path | mode only |
| `oracle_ms` | as `oracle`, and the x2, x3 positions are also re-searched against the current block (cheating): ceiling with perfect alignment | mode only |

BD-rate on PSNR-Y, total bits including side information, P-frames,
compared with plain quarter-pel copy (`qpel`). Negative = fewer bits.

### Series predictors vs plain quarter-pel copy (BD-rate on PSNR-Y, total bits)

| clip | qpel vs x264 veryfast | avg | extrap | dct3d | series | back | lsq | oracle | oracle_ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| akiyo_cif | +13% | -2% | +0% | +0% | -2% | +0% | -0% | -4% | -9% |
| crew_cif | +48% | -2% | +1% | +2% | -0% | +0% | -1% | -7% | -11% |
| foreman_cif | +64% | -4% | +1% | +1% | -3% | +0% | -0% | -8% | -13% |
| hall_monitor_cif | +55% | -14% | +0% | +0% | -13% | +0% | -1% | -18% | -24% |
| news_cif | +43% | -3% | +0% | +0% | -3% | +0% | -0% | -5% | -10% |
| pedestrian_360p | +30% | -2% | +2% | +1% | -0% | +1% | +2% | -1% | -5% |
| screen_720p | +12% | -1% | +0% | +0% | -1% | -0% | -5% | -6% | -7% |
| shields_360p | +71% | -3% | +0% | +0% | -3% | +0% | -1% | -10% | -17% |
| sintel_360p | +75% | -1% | +7% | +4% | +4% | -1% | +1% | -7% | -10% |

### Share of macroblocks using a series mode (q=12)

| clip | avg | extrap | dct3d | series | back | lsq | oracle | oracle_ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| akiyo_cif | 5% | 0% | 1% | 6% | 1% | 0% | 10% | 14% |
| crew_cif | 17% | 6% | 11% | 29% | 26% | 14% | 74% | 78% |
| foreman_cif | 25% | 3% | 6% | 32% | 12% | 2% | 55% | 64% |
| hall_monitor_cif | 39% | 1% | 1% | 40% | 3% | 1% | 51% | 58% |
| news_cif | 6% | 1% | 3% | 9% | 2% | 1% | 14% | 19% |
| pedestrian_360p | 11% | 3% | 5% | 17% | 11% | 7% | 44% | 49% |
| screen_720p | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| shields_360p | 27% | 1% | 2% | 30% | 7% | 3% | 64% | 75% |
| sintel_360p | 6% | 11% | 18% | 24% | 25% | 10% | 47% | 51% |

## What this says

1. **Trend prediction does not work on video.** Extrapolation and the causal
   3D DCT never help (0% to +7%). Frame-to-frame changes are not smooth
   trends, and these predictors add noise: 2·x1 − x2 carries five times the
   noise variance of one frame.
2. **The only thing a series buys is noise averaging.** Averaging two aligned
   past frames saves 1–4% on most clips and 14% on the noisy fixed camera
   (hall_monitor). It is cheap: one extra motion-compensated fetch, no
   search. Worth keeping as a mode.
3. **Fitting weights does not pay.** Weights fitted on the history (`back`)
   or sent (`lsq`) gain 0–1%; screen content, −5% with sent weights, is the
   one exception.
4. **Even the cheating ceiling is modest.** Free weights with perfect
   alignment (`oracle_ms`) reach −5% to −24%. Realistic methods get about a
   third of that. Compare: quarter-pel motion was worth −32% to −42%, and
   the gap to x264 veryfast is +13% to +75%. Better use of the past is not
   where the remaining bits are.
5. **For fixed cameras, the background reference is the stronger form of the
   same idea** (−28% in [ladder.md](ladder.md), vs −14% for averaging): it
   averages over 15 frames instead of 2, and needs no alignment.

Not tested: non-linear or learned predictors (e.g. a neural network over the
history); paths finer than 16x16 blocks; more than 3 taps. The ceilings
above bound only linear 3-frame prediction.

## Decision

Keep: a two-frame average mode, and the background reference for fixed
cameras. Drop: extrapolation, causal 3D DCT, fitted or sent weights.
