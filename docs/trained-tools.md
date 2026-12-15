# Trained classical tools

Direction (from the project owner): a classical codec whose parameters are
learned from data ("hyperparameter-trained"), not a neural codec. Owner's
requirements for this: streams are long and stable (hours/days of the same
scene), decoders may ship trained tables of any size, and public datasets
may be used for training.

Setup: training on 25 Xiph CIF clips that are **not** in the test set
(`media/train/`, 90 frames each, not committed: bowing, bridge_close,
bridge_far, bus, city, coastguard, container, deadline, flower, football,
harbour, highway, husky, ice, mad900, mobile, mother_daughter, pamphlet,
paris, sign_irene, silent, soccer, students, tempete, waterfall). Testing on
the 8 usual CIF/360p clips in the closed-loop ladder, all 90 frames,
`scripts/quick_ladder.py --frames 90`, baseline `mvp:none` (quarter-pel
16x16 blocks with the fixed search).

Two ways to learn each tool:

* **offline**: trained once on the training clips, shipped with every
  decoder;
* **online**: both ends keep refitting on decoded data as the stream runs,
  with exponential forgetting (no bits). Suited to long stable streams.

## 1. Interpolation filter

Bilinear quarter-pel interpolation replaced by one 6x6 filter per
quarter-pel phase (15 phases, 36 taps each, `crates/sprung-bench/src/interp.rs`).

* Offline (`@aif`): `ladder --train-aif media/aif.txt media/train/*.y4m`.
  Three rounds of motion search with the current filters and a
  least-squares refit; mean absolute prediction error on the training clips
  3.29 → 3.10. About 30 s on 4 cores.
* Online (`@online`, `@aif+online`): after each frame, both ends add the
  pairs (previous reconstruction through the transmitted vector → new
  reconstruction) to the normal equations, forgetting factor 0.95 per frame,
  ridge pull 0.01 towards the starting filters, and re-solve.
* Every filter is normalized to unit DC gain. Without that, online learning
  on crew (camera flashes) learned a brightness gain from flash frames and
  lost 17–19%.

BD-rate vs bilinear (PSNR-Y, total bits; negative = fewer bits):

| clip | offline | online from bilinear | online from offline |
|---|---:|---:|---:|
| akiyo_cif | -4% | -6% | -9% |
| crew_cif | -5% | -2% | -3% |
| foreman_cif | -6% | -1% | -6% |
| hall_monitor_cif | +4% | -1% | +3% |
| news_cif | -2% | -1% | +0% |
| pedestrian_360p | -3% | -0% | +2% |
| shields_360p | -14% | -6% | -13% |
| sintel_360p | -7% | -2% | -4% |

Encoder time 1.5–1.7x the bilinear model (36 taps instead of 4; unoptimized).

Findings:

* **Offline-trained filters are a clear win**: −2% to −14% on 7 of 8 clips,
  about −5% on average, including content unlike the training set (360p,
  animation). The decoder cost is a 6x6 filter instead of bilinear, cheap
  for strong receivers.
* **The noisy fixed camera (hall_monitor) prefers bilinear** (+4%): its
  slight blur averages noise. Online learning from bilinear finds a better
  filter for it (−1%).
* **Online learning helps fixed cameras** (akiyo: −9% vs −4% offline), and is
  neutral to slightly harmful on moving content. These clips are 3 seconds;
  the long streams online learning is meant for will need longer test
  footage.
* The encoder can choose bilinear, offline or online per stream (or per
  frame) at no cost; the best of the three gives −1% to −14%.

## 2. Transforms

The fixed 8x8 DCT replaced by trained 64x64 KLTs (eigenvectors of the
residual covariance; one for luma, one for chroma; `crates/sprung-bench/src/klt.rs`).
Training: `ladder --train-klt media/klt.txt media/train/*.y4m` codes the
training clips with the base model at q = 9 and collects 3.5M luma and 1.8M
chroma residual blocks.

* Predicted gain of one KLT over the DCT (Gaussian, high rate): 0.018 bits
  per luma coefficient, 0.044 per chroma coefficient. Averaged over many
  blocks, residuals look like what the DCT already assumes.
* Measured (BD-rate vs DCT, 90 frames): offline KLT 0% to +2%; KLT refit
  online from decoded residuals +4% to +9% (quantized residuals are a
  biased sample); both +3% to +8%.

| clip | offline KLT | online KLT | online from offline |
|---|---:|---:|---:|
| akiyo_cif | +2% | +9% | +8% |
| foreman_cif | +0% | +4% | +3% |
| hall_monitor_cif | +2% | +6% | +5% |
| shields_360p | +1% | +4% | +4% |

* Several trained transforms with a per-block choice (as VVC's multiple
  transform selection) were estimated before building them: Lloyd
  iterations on 293k training blocks with energy, each block picking the
  transform with the sparsest coefficients (L1 rate proxy), each transform
  refit as its cluster's KLT. Savings per 8x8 block vs the DCT, against the
  cost of the index:

| transforms | proxy saving (bits/block) | index (bits/block) |
|---:|---:|---:|
| 1 | -0.81 | 0 |
| 2 | 0.76 | 1 |
| 4 | 2.25 | 2 |
| 8 | 3.67 | 3 |
| 16 | 4.85 | 4 |

  At most ~0.85 bits per block net, on training data, with an optimistic
  proxy: under 2% of a typical block's bits. Not built.

**Transforms are not where training pays.** The DCT stays.
