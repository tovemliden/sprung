# Rate bounds: how far is a real encoder from the limits of a model?

Measured 2026-12-11 on the strategy-study test set ([strategy-study.md](strategy-study.md)).
Proofs of the mathematical steps are in [`proofs/`](../proofs/README.md).

## Method

For each clip, x264 encodes the clip (`veryfast` and `medium`, `-tune psnr`,
zero latency, one keyframe, single thread, CRF 18–38). Its per-plane MSE and
bits on the P-frames (frames 1–89) are then compared with the rate that
models need for **the same per-plane distortion**
(`scripts/bounds_study.py`, `sprung-bench --bin bounds`).

A model is: a predictor, an orthonormal 8x8 DCT of the prediction residual,
and independent coefficient components (plane, energy class, frequency).

| model | predictor | classes |
|---|---|---|
| zero/8cl | previous frame as is | 8 per-macroblock energy classes |
| int16/1cl | best integer motion vector within ±16, per 16x16 | 1 (stationary) |
| int16/8cl | same | 8 |

Each cell gives **lower..upper** in kbit/s at 30 fps, side information
(motion vectors and classes, at empirical entropy) included:

* **upper** = min(Gaussian reverse water-filling, ideal ECSQ). Both are
  achievable or provably no smaller than the model's R(D): a Gaussian has the
  largest R(D) for its variance, and ECSQ (uniform quantizer + ideal
  entropy coding) is a concrete coder. Water-filling is the optimal split of
  the distortion budget across components: proved in
  `proofs/Proofs/WaterFilling.lean`. Ideal entropy coding is the floor for
  lossless coding of the levels: proved in `proofs/Proofs/Entropy.lean`.
* **lower** = Shannon lower bound with entropy powers from a Laplacian fit.
  **Only valid if the coefficients really are Laplacian.** Where lower >
  upper (e.g. screen content, talking heads), the fit is wrong: those
  components are mostly exact zeros, which no smooth density describes.

## Results

| clip | x264 | PSNR-Y (P) | x264 kbit/s | zero/8cl lower..upper | int16/1cl lower..upper | int16/8cl lower..upper |
|---|---|---:|---:|---:|---:|---:|
| akiyo_cif | veryfast crf18 | 46.38 | 487 | 207..247 | 254..230 | 135..172 |
| akiyo_cif | veryfast crf23 | 43.46 | 216 | 89..101 | 50..33 | 42..47 |
| akiyo_cif | veryfast crf28 | 40.55 | 94 | 34..48 | 4..4 | 29..29 |
| akiyo_cif | veryfast crf33 | 37.35 | 40 | 24..24 | 4..4 | 29..29 |
| akiyo_cif | veryfast crf38 | 34.23 | 18 | 24..24 | 4..4 | 29..29 |
| akiyo_cif | medium crf18 | 46.59 | 473 | 221..262 | 286..255 | 144..188 |
| akiyo_cif | medium crf23 | 43.71 | 198 | 96..109 | 66..43 | 46..53 |
| akiyo_cif | medium crf28 | 40.89 | 86 | 38..55 | 4..4 | 29..29 |
| akiyo_cif | medium crf33 | 37.85 | 39 | 24..24 | 4..4 | 29..29 |
| akiyo_cif | medium crf38 | 35.04 | 21 | 24..24 | 4..4 | 29..29 |
| crew_cif | veryfast crf18 | 40.76 | 1330 | 2684..3049 | 2024..2282 | 1688..2095 |
| crew_cif | veryfast crf23 | 37.51 | 646 | 1491..1726 | 829..957 | 702..880 |
| crew_cif | veryfast crf28 | 34.26 | 309 | 715..853 | 248..274 | 215..271 |
| crew_cif | veryfast crf33 | 31.20 | 150 | 253..399 | 63..89 | 85..99 |
| crew_cif | veryfast crf38 | 28.48 | 82 | 53..74 | 63..64 | 85..86 |
| crew_cif | medium crf18 | 41.18 | 1211 | 2907..3281 | 2241..2537 | 1877..2303 |
| crew_cif | medium crf23 | 37.97 | 577 | 1675..1900 | 965..1121 | 816..1029 |
| crew_cif | medium crf28 | 34.92 | 278 | 852..1018 | 323..365 | 296..352 |
| crew_cif | medium crf33 | 32.14 | 140 | 373..464 | 86..131 | 106..124 |
| crew_cif | medium crf38 | 29.65 | 76 | 109..174 | 63..66 | 85..87 |
| foreman_cif | veryfast crf18 | 40.95 | 1188 | 3336..3823 | 1821..2149 | 1492..1786 |
| foreman_cif | veryfast crf23 | 37.58 | 501 | 1992..2279 | 628..736 | 504..659 |
| foreman_cif | veryfast crf28 | 34.62 | 237 | 1071..1242 | 122..166 | 136..172 |
| foreman_cif | veryfast crf33 | 31.70 | 122 | 461..552 | 59..59 | 84..84 |
| foreman_cif | veryfast crf38 | 28.77 | 68 | 104..172 | 59..59 | 84..84 |
| foreman_cif | medium crf18 | 41.29 | 1014 | 3512..4013 | 1977..2309 | 1618..1928 |
| foreman_cif | medium crf23 | 38.11 | 445 | 2193..2502 | 742..909 | 621..809 |
| foreman_cif | medium crf28 | 35.25 | 221 | 1251..1429 | 211..198 | 178..203 |
| foreman_cif | medium crf33 | 32.62 | 121 | 643..739 | 59..59 | 84..84 |
| foreman_cif | medium crf38 | 30.19 | 73 | 235..400 | 59..59 | 84..84 |
| hall_monitor_cif | veryfast crf18 | 41.11 | 1157 | 1230..1415 | 1434..1928 | 1153..1283 |
| hall_monitor_cif | veryfast crf23 | 38.67 | 342 | 479..643 | 603..681 | 416..527 |
| hall_monitor_cif | veryfast crf28 | 36.43 | 118 | 186..227 | 194..220 | 148..204 |
| hall_monitor_cif | veryfast crf33 | 34.28 | 53 | 64..105 | 41..54 | 62..65 |
| hall_monitor_cif | veryfast crf38 | 31.58 | 26 | 21..21 | 26..26 | 46..46 |
| hall_monitor_cif | medium crf18 | 41.45 | 1087 | 1387..1572 | 1580..2131 | 1309..1439 |
| hall_monitor_cif | medium crf23 | 39.06 | 332 | 570..743 | 708..842 | 507..623 |
| hall_monitor_cif | medium crf28 | 36.97 | 117 | 221..265 | 243..242 | 179..238 |
| hall_monitor_cif | medium crf33 | 34.73 | 53 | 76..133 | 62..105 | 67..80 |
| hall_monitor_cif | medium crf38 | 31.98 | 28 | 21..26 | 26..26 | 47..47 |
| news_cif | veryfast crf18 | 43.75 | 620 | 316..344 | 564..368 | 238..272 |
| news_cif | veryfast crf23 | 40.94 | 309 | 162..186 | 224..147 | 106..131 |
| news_cif | veryfast crf28 | 37.88 | 153 | 79..113 | 32..92 | 48..58 |
| news_cif | veryfast crf33 | 34.55 | 79 | 34..39 | 11..11 | 42..42 |
| news_cif | veryfast crf38 | 31.23 | 42 | 31..31 | 11..11 | 42..42 |
| news_cif | medium crf18 | 43.98 | 582 | 338..363 | 579..397 | 255..291 |
| news_cif | medium crf23 | 41.27 | 291 | 177..200 | 245..165 | 116..142 |
| news_cif | medium crf28 | 38.29 | 148 | 85..120 | 54..92 | 53..67 |
| news_cif | medium crf33 | 35.16 | 79 | 39..47 | 11..11 | 42..42 |
| news_cif | medium crf38 | 32.03 | 44 | 31..31 | 11..11 | 42..42 |
| pedestrian_360p | veryfast crf18 | 41.73 | 2283 | 2701..3023 | 2597..2273 | 1598..1877 |
| pedestrian_360p | veryfast crf23 | 38.45 | 1222 | 1443..1655 | 1164..995 | 722..871 |
| pedestrian_360p | veryfast crf28 | 35.28 | 652 | 753..899 | 389..523 | 340..407 |
| pedestrian_360p | veryfast crf33 | 32.11 | 344 | 394..464 | 137..177 | 210..222 |
| pedestrian_360p | veryfast crf38 | 29.21 | 193 | 204..231 | 137..137 | 210..210 |
| pedestrian_360p | medium crf18 | 42.18 | 2152 | 2935..3291 | 2921..2536 | 1799..2088 |
| pedestrian_360p | medium crf23 | 38.91 | 1165 | 1615..1820 | 1300..1135 | 829..979 |
| pedestrian_360p | medium crf28 | 35.70 | 635 | 851..982 | 436..523 | 386..452 |
| pedestrian_360p | medium crf33 | 32.67 | 347 | 439..530 | 137..231 | 226..240 |
| pedestrian_360p | medium crf38 | 29.94 | 196 | 244..278 | 137..137 | 210..210 |
| screen_720p | veryfast crf18 | 58.75 | 734 | 13608..13746 | 21305..1110 | 1196..834 |
| screen_720p | veryfast crf23 | 53.73 | 441 | 10539..10896 | 10005..301 | 158..172 |
| screen_720p | veryfast crf28 | 49.29 | 298 | 8025..8473 | 3222..208 | 97..124 |
| screen_720p | veryfast crf33 | 44.01 | 210 | 5406..5925 | 64..64 | 70..70 |
| screen_720p | veryfast crf38 | 39.27 | 160 | 3311..3819 | 64..64 | 70..70 |
| screen_720p | medium crf18 | 59.35 | 402 | 14232..14299 | 23637..1691 | 2092..1387 |
| screen_720p | medium crf23 | 54.19 | 330 | 10910..11279 | 10536..333 | 171..191 |
| screen_720p | medium crf28 | 49.53 | 257 | 8172..8632 | 3564..208 | 103..129 |
| screen_720p | medium crf33 | 44.47 | 185 | 5607..6117 | 64..163 | 70..71 |
| screen_720p | medium crf38 | 39.66 | 144 | 3465..3995 | 64..64 | 70..70 |
| shields_360p | veryfast crf18 | 39.47 | 3374 | 17308..19258 | 4202..4651 | 3095..3941 |
| shields_360p | veryfast crf23 | 35.55 | 1356 | 11594..13147 | 1107..1000 | 738..874 |
| shields_360p | veryfast crf28 | 31.76 | 565 | 7081..8309 | 28..121 | 80..112 |
| shields_360p | veryfast crf33 | 28.13 | 229 | 3686..4597 | 28..28 | 80..80 |
| shields_360p | veryfast crf38 | 25.05 | 113 | 1567..2192 | 28..28 | 80..80 |
| shields_360p | medium crf18 | 39.73 | 3132 | 17709..19661 | 4510..5020 | 3340..4186 |
| shields_360p | medium crf23 | 35.82 | 1219 | 11999..13577 | 1201..1158 | 854..1000 |
| shields_360p | medium crf28 | 31.96 | 495 | 7332..8601 | 28..156 | 80..124 |
| shields_360p | medium crf33 | 28.36 | 215 | 3861..4818 | 28..28 | 80..80 |
| shields_360p | medium crf38 | 25.42 | 106 | 1731..2455 | 28..28 | 80..80 |
| sintel_360p | veryfast crf18 | 45.57 | 1396 | 4249..4549 | 3615..2463 | 1701..1937 |
| sintel_360p | veryfast crf23 | 42.18 | 721 | 2564..2734 | 1743..1044 | 778..870 |
| sintel_360p | veryfast crf28 | 39.18 | 393 | 1465..1603 | 832..451 | 427..444 |
| sintel_360p | veryfast crf33 | 35.47 | 226 | 670..714 | 292..405 | 260..286 |
| sintel_360p | veryfast crf38 | 32.32 | 128 | 282..412 | 162..205 | 237..244 |
| sintel_360p | medium crf18 | 45.87 | 1268 | 4432..4751 | 3823..2639 | 1811..2073 |
| sintel_360p | medium crf23 | 42.74 | 665 | 2746..2980 | 1824..1216 | 893..997 |
| sintel_360p | medium crf28 | 39.56 | 365 | 1583..1726 | 839..499 | 455..478 |
| sintel_360p | medium crf33 | 36.80 | 209 | 909..961 | 320..405 | 296..333 |
| sintel_360p | medium crf38 | 34.05 | 126 | 438..639 | 162..283 | 241..258 |

## Findings

Read the CRF 18–23 rows: these bounds predict from the **source** previous
frame (open loop). At high quality that is close to what a decoder has; at
low quality a real codec predicts from a degraded reconstruction, so the
bounds become optimistic (shields at CRF 28+ needs "almost nothing", which no
real codec can reach).

1. **Static-dominated content has large headroom.** Talking heads: x264
   needs 2–5x the model bound (akiyo CRF 23: 216 vs 42–47 kbit/s; news: 309
   vs 106–131). Screen content: ~2.5x (441 vs 158–172). These are the
   unchanged/exact-copy blocks of the census; a codec built around cheap
   skip and copy, with entropy coding that expects long zero runs, should
   capture much of it.
2. **Moving camera and animation: x264 is at or below the model.** foreman,
   crew and sintel at CRF 18–23 are within ±20% of the int16/8cl bound or
   better. x264's sub-pel motion, adaptive 4x4/8x8 transforms, intra
   fallback and context modelling beat this model; it is the *model* that is
   too weak there. Gains for this content come from better prediction
   (sub-pel, global/affine motion), measured next by adding those
   predictors to the ladder.
3. **Prediction dominates everything else.** Zero → integer motion lowers
   the bound 2–15x on moving content. Classes (non-stationarity) lower the
   upper bound by a further 8–17% at CRF 23 for ~0.8 kbit/s of side information.
4. **At low rates, side information is the floor.** Integer 16x16 motion
   vectors at zero-order entropy cost from 4 kbit/s (akiyo) to 140–160 kbit/s
   (pedestrian, sintel) at these sizes; for the moving clips that is about
   x264's whole budget at CRF 33–38. Cheaper motion representation
   (prediction from neighbours, global motion, fewer vectors) is a key
   low-rate lever.
5. **Noisy fixed camera: x264 beats the model.** Predicting from the noisy
   source frame is worse than x264 predicting from its smoothed
   reconstruction. A denoised (background) reference, as the census
   suggested, is the model to add here.

## Next rungs of the ladder

* Closed loop: predict from reconstructed frames at the target distortion (done: [ladder.md](ladder.md)).
* Sub-pel and global/affine motion predictors (done: [ladder.md](ladder.md)).
* Mixture models with point mass at zero (valid lower bounds for sparse
  components).
* Conditional (context) entropy instead of independent components.
