# Cheaper motion: bits against encoder work

The gap analysis (`docs/gap.md`) found the full ±16 integer motion search to be
91% of the encoder's estimated work. This compares general alternatives, scored
with the objective (`docs/objective.md`): honest bits at equal colour-weighted
PSNR (BD-rate against the full search; positive = more bits) and estimated
scalar operations per 16×16 macroblock.

| option | what the camera does |
|---|---|
| full ±16 (baseline) | tests all 1,089 integer positions, then 16 quarter-pel candidates |
| fast | tests the vectors of the left, top and top-right blocks and of the same block in the last frame, then a ±1 diamond until it stops improving; same quarter-pel step |
| fast + parabola | fast, then the quarter-pel offset is read off a parabola through the SADs at −1, 0, +1 on each axis: 4 extra integer SADs, no interpolation search |
| receiver, no refine | no search: the receiver estimates motion between the two latest decoded frames, projects it one frame ahead and returns it over the return path; the camera only chooses between that vector and the usual predicted one |
| receiver + sub-pel | the same, plus the quarter-pel step on the camera |
| no motion | each block predicted from the same place in the last frame |

36 clips, 30 frames, steps 9–40. Reproduce:
`GAP_CACHE=dir scripts/motion_cost.py --frames 30 clips...`, then
`scripts/motion_cost.py --report out.json`.

## Results

| clip | fast | fast + parabola | receiver, no refine | receiver + sub-pel | no motion |
|---|---:|---:|---:|---:|---:|
| akiyo_cif | +0% | +9% | +89% | +2% | +112% |
| crew_cif | -4% | +3% | +96% | -6% | +98% |
| foreman_cif | +2% | +12% | +215% | +8% | +266% |
| hall_monitor_cif | -0% | +4% | +26% | +1% | +22% |
| news_cif | +0% | +8% | +75% | +2% | +87% |
| pedestrian_360p | +1% | +8% | +103% | +10% | +110% |
| shields_360p | -0% | +3% | +104% | +1% | +313% |
| sintel_360p | -4% | +5% | +221% | +12% | +296% |
| bowing_cif | static | static | static | static | static |
| bridge_close_cif | +0% | +11% | +24% | +1% | +24% |
| bridge_far_cif | +0% | +26% | +131% | +2% | +131% |
| bus_cif | +2% | +11% | +92% | +10% | +198% |
| city_cif | +0% | +19% | +221% | +2% | +390% |
| coastguard_cif | +0% | +10% | +94% | +1% | +176% |
| container_cif | -0% | +11% | +104% | +3% | +104% |
| deadline_cif | +0% | +7% | +106% | +2% | +129% |
| flower_cif | +0% | +10% | +64% | +0% | +201% |
| football_cif | +3% | +11% | +90% | +15% | +102% |
| harbour_cif | +0% | +7% | +109% | +2% | +138% |
| highway_cif | +4% | +16% | +283% | +12% | +264% |
| husky_cif | +0% | +5% | +42% | +1% | +83% |
| ice_cif | +2% | +12% | +88% | +6% | +140% |
| mad900_cif | -0% | +9% | +154% | +1% | +187% |
| mobile_cif | +0% | +13% | +75% | +1% | +124% |
| mother_daughter_cif | +0% | +7% | +162% | +4% | +177% |
| pamphlet_cif | static | static | static | static | static |
| paris_cif | +1% | +5% | +52% | +0% | +81% |
| sign_irene_cif | +2% | +8% | +94% | +7% | +108% |
| silent_cif | +2% | +6% | +97% | +6% | +93% |
| soccer_cif | +1% | +12% | +175% | +7% | +268% |
| students_cif | +0% | +9% | +100% | +1% | +116% |
| tempete_cif | -0% | +9% | +77% | +0% | +79% |
| waterfall_cif | +0% | +8% | +193% | +1% | +203% |
| pedestrian_area_roi | -20% | -15% | +90% | +9% | +40% |
| rush_hour_roi | +2% | +12% | +210% | +33% | +120% |
| station2_roi | +1% | +19% | +1311% | +59% | +1299% |
| **median** | **+0%** | **+9%** | **+100%** | **+2%** | **+129%** |
| worst | +4% | +26% | +1311% | +59% | +1299% |

| option | camera ops per macroblock | vs full search | receiver ops per macroblock |
|---|---:|---:|---:|
| full ±16 | 556.1 k | — | 0 k |
| fast | 55.2 k | 10× less | 0 k |
| fast + parabola | 16.2 k | 34× less | 0 k |
| receiver, no refine | 13.4 k | 41× less | 487 k |
| receiver + sub-pel | 54.4 k | 10× less | 487 k |
| no motion | 8.3 k | 67× less | 0 k |

"static": bowing and pamphlet barely change; every option codes them within a
few bits of the others.

For a 1024×1024 frame (4,096 macroblocks): full search ≈ 2.3 billion scalar
operations, fast ≈ 230 million, fast + parabola ≈ 66 million, no motion ≈ 34
million (that floor is one prediction plus the transforms). These are counted
estimates, not camera timings.

## Findings

1. **The full search is wasted work.** Testing a few predicted vectors and
   refining locally costs 0% bits (median, worst +4%) at a tenth of the work.
   On pedestrian_area_roi it is 20% *better*: propagated vectors follow motion
   larger than the full search's ±16 range.
2. **The quarter-pel step then dominates** (46 of 55 k operations). Reading it
   off the integer SADs instead costs +9% bits (worst +26%) for another 3.4×
   less work: 34× less than the full search, about twice the no-motion floor.
3. **Motion is worth keeping:** without it, bits double (median +129%).
4. **Receiver-estimated motion does not pay.** Extrapolated vectors alone cost
   +100%; with the camera's quarter-pel step they come close (+2%), but then the
   camera does as much work as the fast search, and the receiver does a full
   search per stream. Motion does not continue smoothly enough from one frame
   to the next (as `docs/series-prediction.md` found for pixels).

## Recommendation

Use the fast candidate search. Choose the sub-pel method per CPU budget: the
interpolation step (0% bits, ~230 M ops per 1024² frame) or the parabola
(+9% bits, ~66 M ops). A step between the two, e.g. the parabola plus one
check of its neighbours, is the obvious next measurement. Real A53 timings
decide which one fits the latency budget.
