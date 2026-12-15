# Where the bits and the work go: per-part gap analysis

Step 2 of the first-principles plan: before changing the codec, measure how far
each part of the model codec (`ladder`, predictor `mvp:none`: quarter-pel
motion with the improved search) is from the best it could do, scored with the
objective in `docs/objective.md`.

Setup: 36 clips (8 test clips, 25 training clips, 3 warped fixed-camera ROI
proxies), 30 frames each, quantizer steps 9, 16, 27 and 40. Reproduce with
`GAP_CACHE=dir scripts/gap_study.py --frames 30 clips...`, then
`scripts/gap_study.py --report out.json`.

## What each column means

All shares are of the **honest bitrate**: coefficient bits from adaptive
probabilities that learn as the stream goes (`gap.rs`), plus side information.

| column | measured as |
|---|---|
| prediction gap | BD-rate (colour-weighted PSNR) of the ceiling predictor `oracle_ms` (best weighted mix of the last three frames, each with its own motion, weights fitted with the true frame in hand) against the practical one. Negative = bits the ceiling would save |
| learning cost | adaptive probabilities minus the free, whole-clip probabilities the earlier studies used |
| context gain | bits saved by the best of four richer context models: number of nonzero levels so far in the block, the left/above blocks' level at the same frequency, the previous frame's co-located level, and all three |
| quantizer gap ≤ | scalar-quantizer bits (ideal entropy) above the Shannon lower bound for the same per-coefficient distortion, treating coefficients as independent. An upper bound on what a better quantizer could save: the bound is loose at low rates |
| side info | motion vectors, prediction modes and per-block energy class |
| colour bits | chroma coefficient bits in blocks whose original colours are mostly inside / outside the wood range |
| motion search share | of estimated encoder operations (below) |

## Results

Shares averaged over the four quantizer steps:

| clip | kbit/frame (q9–q40) | prediction gap | learning cost | context gain | quantizer gap ≤ | side info | colour bits in / out of range | pixels out of range | motion search share of ops |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| akiyo_cif | 10–2.0 | -10% | +2.3% | 1.6% | 29% | 31% | 2% / 0.7% | 18% | 91% |
| crew_cif | 62–11.5 | -17% | -0.3% | 7.8% | 25% | 10% | 11% / 1.1% | 6% | 91% |
| foreman_cif | 55–7.8 | -20% | +0.6% | 5.8% | 25% | 13% | 3% / 0.4% | 12% | 91% |
| hall_monitor_cif | 51–3.0 | -28% | +1.8% | 6.9% | 21% | 14% | 18% / 1.6% | 10% | 91% |
| news_cif | 20–4.3 | -5% | +1.7% | 4.0% | 27% | 19% | 2% / 7.8% | 16% | 91% |
| pedestrian_360p | 118–26.5 | -3% | +0.4% | 6.3% | 18% | 15% | 6% / 0.4% | 5% | 91% |
| shields_360p | 209–32.4 | -20% | -3.0% | 6.4% | 26% | 3% | 6% / 0.9% | 19% | 91% |
| sintel_360p | 24–6.5 | -17% | +4.2% | 4.0% | 35% | 33% | 5% / 0.0% | 0% | 91% |
| bowing_cif | 2–0.4 | +nan% | +3.9% | 6.8% | 6% | 75% | 18% / 0.4% | 11% | 91% |
| bridge_close_cif | 87–6.4 | -9% | +1.1% | 4.3% | 22% | 8% | 17% / 4.2% | 28% | 91% |
| bridge_far_cif | 52–1.6 | -6% | +2.8% | 3.0% | 28% | 24% | 34% / 1.4% | 12% | 91% |
| bus_cif | 121–26.9 | -13% | +0.3% | 8.4% | 14% | 4% | 2% / 0.2% | 15% | 91% |
| city_cif | 78–11.0 | -24% | +0.3% | 5.9% | 23% | 6% | 1% / 0.0% | 2% | 91% |
| coastguard_cif | 91–14.2 | -10% | +0.3% | 3.6% | 20% | 4% | 0% / 0.1% | 11% | 91% |
| container_cif | 28–4.2 | -15% | +0.9% | 4.0% | 37% | 15% | 1% / 0.3% | 24% | 91% |
| deadline_cif | 31–5.4 | -6% | +1.0% | 3.9% | 26% | 14% | 2% / 0.6% | 34% | 91% |
| flower_cif | 118–27.4 | -7% | +0.2% | 5.3% | 18% | 4% | 2% / 3.8% | 21% | 91% |
| football_cif | 132–33.6 | -5% | +0.2% | 5.6% | 12% | 6% | 6% / 0.7% | 9% | 91% |
| harbour_cif | 120–22.5 | -6% | +0.1% | 5.2% | 17% | 2% | 0% / 0.9% | 97% | 91% |
| highway_cif | 50–4.8 | -22% | +1.7% | 3.2% | 29% | 18% | 19% / 0.0% | 4% | 91% |
| husky_cif | 238–65.6 | -13% | -0.1% | 5.1% | 13% | 1% | 0% / 0.4% | 33% | 91% |
| ice_cif | 45–11.1 | -2% | +0.8% | 5.8% | 17% | 13% | 3% / 0.3% | 4% | 91% |
| mad900_cif | 35–5.4 | -7% | +0.8% | 4.0% | 22% | 17% | 4% / 1.5% | 27% | 91% |
| mobile_cif | 179–38.1 | -23% | +0.3% | 5.9% | 17% | 2% | 2% / 4.2% | 42% | 91% |
| mother_daughter_cif | 13–2.0 | +42% | +2.1% | 1.0% | 22% | 38% | 3% / 0.6% | 31% | 91% |
| pamphlet_cif | 3–0.6 | +nan% | +3.0% | 7.9% | 7% | 72% | 19% / 0.3% | 10% | 91% |
| paris_cif | 53–11.3 | -7% | +0.8% | 6.7% | 23% | 8% | 4% / 1.0% | 30% | 91% |
| sign_irene_cif | 41–7.4 | +3% | +1.0% | 4.0% | 20% | 13% | 7% / 0.9% | 35% | 91% |
| silent_cif | 23–4.3 | +0% | +1.1% | 3.4% | 21% | 20% | 4% / 0.2% | 29% | 91% |
| soccer_cif | 78–14.5 | -17% | -0.4% | 7.1% | 17% | 8% | 3% / 0.0% | 1% | 91% |
| students_cif | 21–3.5 | -8% | +1.9% | 3.3% | 33% | 22% | 5% / 1.4% | 25% | 91% |
| tempete_cif | 127–22.5 | -17% | +0.3% | 6.5% | 21% | 3% | 3% / 2.2% | 40% | 91% |
| waterfall_cif | 54–5.3 | -35% | +0.7% | 2.9% | 32% | 8% | 4% / 3.5% | 49% | 91% |
| pedestrian_area_roi | 356–103.0 | +2% | -0.5% | 6.2% | 12% | 19% | 9% / 0.7% | 3% | 91% |
| rush_hour_roi | 305–63.6 | -14% | +0.2% | 3.9% | 15% | 30% | 8% / 0.8% | 3% | 91% |
| station2_roi | 217–28.4 | +49% | +0.2% | 4.1% | 22% | 31% | 7% / 1.1% | 12% | 91% |
| **median (36 clips)** | | -9% | +0.8% | 5.2% | 22% | 14% | 4% / 0.7% | 16% | 91% |

Best context model (count over clips × steps): {'comp+prev': 22, 'comp+all': 120, 'comp': 2}

| step | learning cost | context gain | quantizer gap ≤ | side info |
|---|---:|---:|---:|---:|
| q9 | +0.5% | 3.7% | 16% | 5% |
| q16 | +0.7% | 5.3% | 19% | 9% |
| q27 | +0.7% | 4.7% | 21% | 17% |
| q40 | +0.7% | 5.0% | 27% | 23% |

`nan`: the two clips are so static that the rate–quality curves do not
overlap. Positive prediction gaps (station2, mother_daughter) are not real
losses: the ceiling predictor pays for its extra choices in side information,
which outweighs its gain on near-static content.

The transform was measured earlier (`docs/trained-tools.md`): the ideal
per-clip transform (KLT) is within 0.02 bits per coefficient of the DCT in
theory, and 0 to 2% worse in practice. Its gap is about zero.

### Encoder work

Estimated scalar operations per 16×16 macroblock (`OPS` in `gap_study.py`):

| part | count per macroblock | ops each | ops per macroblock |
|---|---:|---:|---:|
| integer motion search (full ±16) | ~985 positions | 512 (16×16 SAD) | ~505 k |
| sub-pel candidates (interpolate + SAD) | 18 | 2,560 | 46 k |
| transforms (forward + inverse, 8×8) | 12 | 480 | 6 k |
| entropy coding | 6–250 symbols | ~12 | under 3 k |

A 1024×1024 frame (4,096 macroblocks) costs about 2.4 billion scalar
operations, 91% of it in the integer motion search. Even at 16 operations per
NEON instruction that is about 150 million instructions on one Cortex-A53
core, several times the budget.

## Ranking

| part | bits at stake (median) | CPU at stake | verdict |
|---|---:|---:|---|
| Motion search | (bits: see prediction) | **91% of the work** | the first lever: a search that tests a few predicted vectors and refines locally, or works coarse to fine, does a small fraction of the work. Must be measured for its bit cost |
| Side information | **14%** (5% at high rate, 23% at low; 30–75% on near-static clips) | small | the main bit lever at the low rates that matter for volume; mostly saying "nothing changed here" too expensively |
| Quantizer | ≤ 22% (upper bound) | rate-distortion-optimised quantization costs CPU | real but smaller than the bound; typically 5–8% in other codecs. Measure an RD-optimised quantizer |
| Context modelling | 5% with the simplest contexts | negligible | cheap; best context in 120 of 144 cases uses all three cues |
| Prediction | 9% to the linear three-frame ceiling | high | diminishing: the ceiling cheats, and real predictors reached about a third of it before |
| Learning cost | 0.8% | none | the free probabilities of the earlier studies hid almost nothing |
| Colour outside the wood range | **0.7%** of bits | none | the colour rule cannot save much on this material: out-of-range colour is cheap already. Chroma inside the range is 4% |
| Transform | about 0 | | keep the DCT |

So for the bitrate the order is: side information, quantizer, context
modelling, prediction. For CPU the motion search dwarfs everything else.

### Caveats

* The test clips are not wood. The colour split will differ on real footage,
  but with chroma at about 5% of all bits, the colour rule's ceiling stays
  small unless wood footage is unusually colourful.
* Operation counts are estimates of scalar work, not A53 timings.
* The quantizer bound is a bound, not an achievable figure.
