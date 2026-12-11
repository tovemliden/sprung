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

| clip | variant | kbit/s @ PSNR-Y (CRF 20..38) | BD-rate PSNR | BD-rate SSIM | encoder time |
|---|---|---|---:|---:|---:|
| akiyo_cif | full | 334@44.4, 119@40.5, 48@36.7, 23@32.9 | +0.0% | +0.0% | 1.00x |
| akiyo_cif | res75 | 229@40.1, 86@37.8, 35@34.8, 16@31.4 | +28.7% | +22.8% | 0.81x |
| akiyo_cif | res50 | 116@34.5, 48@33.5, 21@31.8, 10@29.3 | +120.0% | +78.6% | 0.57x |
| akiyo_cif | fps50_dup | 297@40.0, 113@38.5, 46@36.1, 21@33.1 | +25.3% | +2.4% | 0.73x |
| akiyo_cif | fps50_mci | 297@43.8, 113@40.8, 46@37.3, 21@33.6 | -12.4% | -14.0% | 0.73x |
| crew_cif | full | 984@38.8, 417@34.9, 182@31.2, 89@27.8 | +0.0% | +0.0% | 1.00x |
| crew_cif | res75 | 691@36.1, 284@33.1, 119@29.9, 56@27.0 | -3.2% | -3.1% | 0.75x |
| crew_cif | res50 | 351@32.3, 141@30.5, 58@28.2, 27@25.8 | -14.6% | -13.5% | 0.46x |
| crew_cif | fps50_dup | 795@29.5, 351@29.2, 156@28.6, 73@27.1 | +95.4% | +15.1% | 0.68x |
| crew_cif | fps50_mci | 795@33.4, 351@32.3, 156@30.6, 73@28.2 | +12.3% | -17.8% | 0.69x |
| foreman_cif | full | 729@38.3, 283@34.4, 129@30.9, 67@27.3 | +0.0% | +0.0% | 1.00x |
| foreman_cif | res75 | 472@34.1, 192@31.9, 87@29.3, 44@26.2 | +10.1% | +3.8% | 0.79x |
| foreman_cif | res50 | 250@30.8, 105@29.4, 49@27.4, 24@24.7 | +3.5% | -3.0% | 0.52x |
| foreman_cif | fps50_dup | 620@29.3, 244@29.0, 113@28.2, 57@26.7 | +92.6% | +32.6% | 0.71x |
| foreman_cif | fps50_mci | 620@35.5, 244@33.8, 113@31.4, 57@28.4 | -10.1% | -17.3% | 0.72x |
| hall_monitor_cif | full | 711@38.8, 171@35.9, 64@33.1, 29@29.5 | +0.0% | +0.0% | 1.00x |
| hall_monitor_cif | res75 | 437@34.6, 125@33.2, 48@31.1, 23@28.0 | +61.4% | +31.4% | 0.75x |
| hall_monitor_cif | res50 | 162@27.9, 59@27.6, 27@26.7, 14@25.0 | +nan% | +288.6% | 0.46x |
| hall_monitor_cif | fps50_dup | 682@34.0, 159@33.2, 57@31.7, 26@29.4 | +68.4% | +12.7% | 0.62x |
| hall_monitor_cif | fps50_mci | 682@37.1, 159@35.4, 57@33.1, 26@30.0 | +4.3% | -9.8% | 0.66x |
| news_cif | full | 479@41.3, 189@37.4, 89@33.4, 44@29.2 | +0.0% | +0.0% | 1.00x |
| news_cif | res75 | 331@36.2, 137@34.1, 62@31.2, 30@27.8 | +22.5% | +13.4% | 0.83x |
| news_cif | res50 | 170@29.8, 78@29.0, 35@27.6, 17@25.4 | +174.0% | +68.0% | 0.57x |
| news_cif | fps50_dup | 413@35.6, 168@34.4, 80@32.2, 39@29.1 | +28.5% | +6.1% | 0.71x |
| news_cif | fps50_mci | 413@38.7, 168@36.5, 80@33.4, 39@29.6 | -0.4% | -9.1% | 0.74x |
| pedestrian_360p | full | 1690@39.6, 803@35.7, 387@32.0, 191@28.3 | +0.0% | +0.0% | 1.00x |
| pedestrian_360p | res75 | 1068@36.3, 515@33.5, 245@30.3, 119@27.1 | -4.2% | -4.0% | 0.67x |
| pedestrian_360p | res50 | 593@32.9, 287@30.9, 135@28.2, 62@25.4 | -8.5% | -6.1% | 0.45x |
| pedestrian_360p | fps50_dup | 1321@26.6, 642@26.4, 315@26.1, 156@25.3 | +nan% | +72.0% | 0.79x |
| pedestrian_360p | fps50_mci | 1321@32.8, 642@32.0, 315@30.6, 156@28.5 | +20.0% | -4.4% | 0.75x |
| screen_720p | full | 522@51.5, 328@45.5, 212@39.7, 137@34.1 | +0.0% | +0.0% | 1.00x |
| screen_720p | res75 | 828@33.7, 419@33.3, 199@32.2, 98@30.3 | +nan% | +284.5% | 0.78x |
| screen_720p | res50 | 503@29.5, 236@29.3, 104@28.8, 52@27.8 | +nan% | +nan% | 0.43x |
| screen_720p | fps50_dup | 438@30.1, 319@30.1, 214@29.9, 142@29.4 | +nan% | +nan% | 0.60x |
| screen_720p | fps50_mci | 438@41.3, 319@41.1, 214@39.4, 142@34.8 | +107.9% | +54.0% | 0.61x |
| shields_360p | full | 1911@36.7, 649@32.3, 244@28.5, 122@25.0 | +0.0% | +0.0% | 1.00x |
| shields_360p | res75 | 1318@31.4, 442@29.1, 165@26.5, 80@23.9 | +39.3% | +39.3% | 0.69x |
| shields_360p | res50 | 715@27.9, 261@26.9, 102@25.2, 48@23.1 | +35.4% | +51.3% | 0.46x |
| shields_360p | fps50_dup | 1642@23.4, 566@23.4, 206@23.3, 85@22.8 | +nan% | +246.6% | 0.65x |
| shields_360p | fps50_mci | 1642@34.0, 566@31.6, 206@28.3, 85@24.9 | -3.4% | -3.3% | 0.68x |
| sintel_360p | full | 1215@43.9, 566@40.0, 284@36.3, 149@32.6 | +0.0% | +0.0% | 1.00x |
| sintel_360p | res75 | 764@40.5, 359@37.8, 177@34.6, 92@31.3 | -6.5% | -9.2% | 0.67x |
| sintel_360p | res50 | 398@37.0, 189@35.0, 94@32.4, 49@29.4 | -15.7% | -19.9% | 0.40x |
| sintel_360p | fps50_dup | 978@27.2, 459@27.2, 224@27.1, 116@26.9 | +nan% | +77.7% | 0.62x |
| sintel_360p | fps50_mci | 978@29.3, 459@29.2, 224@28.9, 116@28.3 | +nan% | +8.5% | 0.67x |

Findings (BD-rate: negative = fewer bits than full resolution and frame rate at equal quality; "nan" = the curves do not overlap, i.e. the variant never reaches the baseline's quality):

* **Lower resolution helps only some content:** −4% to −20% on crew,
  pedestrian and sintel (soft detail, motion blur), but +23% to +288% on talking
  heads, the noisy fixed camera and fine-detail pans, and screen text becomes
  unusable. It halves encoder time.
* **Half frame rate + receiver interpolation:** −10% to −18% (SSIM) on talking
  heads, foreman and crew, roughly neutral on most other clips, +54–108% on
  screen content (interpolation smears text). Encoder time about 0.7x.
  Plain frame repetition is always worse than interpolation.
* So these are **per-stream adaptive options**, not defaults, and screen
  content must stay at full resolution and rate (it is cheap to code anyway:
  see §1). A learned upscaler/interpolator on strong receivers should move
  the break-even points; worth a dedicated test with real models.



## Limits of this study

* PSNR and SSIM are fidelity metrics. For human viewers, VMAF or a
  subjective check is the better judge, especially for frame-rate reduction
  and learned upscaling. VMAF could not be built in this session.
* Receiver-side processing here is classical (lanczos, `minterpolate`). A
  learned upscaler or interpolator would move the break-even points in favour
  of these strategies; that needs a separate study with real models.
