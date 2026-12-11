# Strategy study: where can bitrate and CPU be saved?

Measured 2026-12-11 on the phase 0 machine. Purpose: choose the codec's
strategies from data instead of carrying over H.264/HEVC conventions.

Requirements behind this study (from the user): all content types (fixed
cameras, moving cameras/people, screen/UI/rendered, mixed); humans watch the
result; receivers may spend more compute than the sender; public test clips
for now.

## Test set (`media/set/`, not committed)

90 frames each, all labelled 30 fps (frame-exact comparisons).

| clip | type | size | source |
|---|---|---|---|
| hall_monitor_cif | fixed camera, noisy, people walking | 352x288 | Xiph derf |
| pedestrian_360p | fixed camera, busy street | 640x360 | Xiph `pedestrian_area_1080p25`, downscaled |
| akiyo_cif, news_cif | static talking heads | 352x288 | Xiph derf |
| foreman_cif, crew_cif | moving camera, people | 352x288 | Xiph derf |
| shields_360p | camera pan, fine detail | 640x360 | Xiph `720p50_shields_ter`, downscaled |
| sintel_360p | rendered animation | 640x360 | Xiph `sintel_trailer_2k_480p24`, frames 500–589 |
| screen_720p | code editor: typing, scrolling, menu, cursor | 1280x720 | rendered with headless Chromium (lossless) |

## 1. Temporal redundancy census

`cargo run --release -p sprung-bench --bin redundancy -- media/set/*.y4m`

Share of 16x16 luma blocks (frames 1–89) in the first category they satisfy,
on source frames (an upper bound for what each strategy can cover):
unchanged vs previous frame (mean |diff| ≤ 2) → exact copy at some
displacement within ±16 → matches a per-pixel median background of the last
15 frames → motion-predictable (best SAD ≤ 6/pixel) → new.

| clip | size | unchanged | exact copy | background | motion | new | mean SAD/px of new |
|---|---|---:|---:|---:|---:|---:|---:|
| akiyo_cif | 352x288 | 91.1% | 0.0% | 0.1% | 8.2% | 0.7% | 7.8 |
| crew_cif | 352x288 | 21.3% | 0.0% | 0.7% | 60.8% | 17.2% | 10.7 |
| foreman_cif | 352x288 | 18.3% | 0.0% | 0.5% | 75.1% | 6.1% | 8.6 |
| hall_monitor_cif | 352x288 | 42.2% | 0.0% | 28.3% | 25.8% | 3.7% | 10.7 |
| news_cif | 352x288 | 87.2% | 0.0% | 0.0% | 9.7% | 3.1% | 10.0 |
| pedestrian_360p | 640x360 | 48.7% | 0.1% | 0.6% | 36.7% | 13.8% | 10.3 |
| screen_720p | 1280x720 | 90.6% | 8.9% | 0.1% | 0.3% | 0.2% | 17.6 |
| shields_360p | 640x360 | 1.8% | 0.0% | 0.1% | 87.6% | 10.6% | 11.9 |
| sintel_360p | 640x360 | 55.2% | 0.0% | 0.2% | 38.7% | 5.8% | 15.7 |

Findings:

* **Screen:** 91% of blocks unchanged, 9% are exact copies (the scroll),
  ~0.2% new. Lossless skip and exact block copy cover almost everything; an
  exact (hash) match is far cheaper to find than a motion search.
* **Talking heads:** 87–91% unchanged; skip dominates.
* **Noisy fixed camera (hall_monitor):** 28% of blocks match the *denoised*
  background but not the noisy previous frame. A clean background reference
  adds a large share on top of plain skipping.
* **Moving camera / pans (shields, foreman, crew):** 2–21% unchanged, 61–88%
  motion-predictable: conventional motion prediction carries the load.
* Every clip mixes categories, so the choice must be made per block, not per
  stream.

## 2. Transform choice on real residuals

`cargo run --release -p sprung-bench --bin transforms -- media/set/*.y4m`

Motion-compensated residuals (best integer vector ±16 vs previous source
frame, unchanged blocks excluded). For each orthonormal transform: uniform
quantizer sweep, rate = per-position zero-order entropy of the quantized
values, distortion = MSE. BD-rate vs the 8x8 DCT (positive = more bits).

| clip | residual blocks | dct4 vs dct8 | dct16 vs dct8 | wht8 vs dct8 | none vs dct8 |
|---|---:|---:|---:|---:|---:|
| akiyo_cif | 3132 | +1.6% | +12.8% | +13.2% | +42.8% |
| crew_cif | 27729 | +10.1% | -0.4% | +10.9% | +106.4% |
| foreman_cif | 28800 | -1.5% | +5.5% | +10.0% | +22.5% |
| hall_monitor_cif | 20363 | +5.7% | +0.7% | +11.9% | +42.6% |
| news_cif | 4513 | +2.6% | +8.0% | +18.7% | +51.2% |
| pedestrian_360p | 41977 | +7.4% | +5.1% | +23.4% | +126.4% |
| screen_720p | 30206 | -34.0% | +45.9% | +3.0% | -11.7% |
| shields_360p | 80389 | -1.0% | +6.1% | +3.5% | +22.8% |
| sintel_360p | 36654 | +8.4% | +5.9% | +21.7% | +159.6% |

Findings:

* **Natural and rendered video: the 8x8 DCT is the best single transform**
  or within 2% of the best. A multiply-free Walsh–Hadamard costs 3–23% more
  bits; skipping the transform costs 22–160% more.
* **Screen content is the opposite:** 4x4 DCT −34%, no transform −12%
  versus 8x8 (sharp text edges spread energy across all DCT frequencies).
* Some camera clips prefer 4x4 (foreman, shields), so an adaptive per-block
  choice (8x8 / 4x4 / transform skip) should beat any fixed size.
* Caveats: entropy proxy, not a real coder; motion-vector bits not counted;
  residuals against source, not reconstructed, frames.

## 3. Moving work to the receiver

`scripts/strategy_study.py media/set/*.y4m`

x264 `veryfast` (single thread, zerolatency) as a neutral proxy codec, CRF
20–38. Variants are compared with full resolution and frame rate at equal
quality, measured against the original frames at full size and rate.
`res75`/`res50`: encode at 75%/50% width and height, receiver upscales with
lanczos. `fps50_dup`/`fps50_mci`: encode every other frame, receiver repeats
frames or motion-interpolates them (ffmpeg `minterpolate`). Encoder time
includes ffmpeg start-up, so it understates the savings at small sizes.

_Results pending: the run was still in progress at this commit._



## Limits of this study

* PSNR and SSIM are fidelity metrics. For human viewers, VMAF or a
  subjective check is the better judge, especially for frame-rate reduction
  and learned upscaling. VMAF could not be built in this session.
* Receiver-side processing here is classical (lanczos, `minterpolate`). A
  learned upscaler or interpolator would move the break-even points in favour
  of these strategies; that needs a separate study with real models.
