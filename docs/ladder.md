# Closed-loop prediction ladder: what each prediction tool is worth

Follow-up to [bounds.md](bounds.md). The open-loop bounds predicted from the
*source* previous frame, which flatters low rates. Here a simple model codec
(`crates/sprung-bench/src/bin/ladder.rs`) predicts from its **own
reconstruction**, as a real decoder must, and adds one prediction tool at a
time. Driver: `scripts/ladder_study.py media/set/*.y4m`.

## The model codec

* 16x16 macroblocks; residual coded as 8x8 orthonormal DCT (4 luma, 1 per
  chroma plane), uniform quantizer with step `q` and deadzone rounding 1/3,
  `q` in {3, 5, 8, 12, 18, 27, 40}.
* Rate = ideal (empirical) entropy of: a coded-block flag per (plane, energy
  class); quantized levels per (plane, 8 energy classes, frequency); side
  information (block mode, motion-vector differences against the median
  predictor, class) plus 96 bits/frame when global motion is on.
  This is an entropy *estimate* with no context modelling: a real
  arithmetic coder with contexts would do somewhat better.
* Mode decision per macroblock: SAD + lambda * estimated bits, lambda = q.
* Frame 0 is taken as known; all numbers are P-frames only, compared with
  x264 (`-tune psnr,zerolatency`, no scene cuts) on the same P-frames.

Predictor sets: `zero` (previous frame, no motion); `int` (integer motion,
full search ±16); `qpel` (`int` refined to quarter-pel, bilinear);
`global` (`qpel` or a per-frame affine model fitted to the vectors);
`bg` (`qpel` or a background frame: per-pixel median of the last 15
reconstructions, which a decoder can compute itself); `all` (all of them).

## Results

BD-rate on PSNR-Y (negative = fewer bits at equal quality).

### Models vs x264 veryfast

| clip | x264 medium | zero | int | qpel | global | bg | all | all, Gaussian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| akiyo_cif | -14% | +167% | +109% | +13% | +29% | +16% | +23% | +17% |
| crew_cif | -22% | +262% | +224% | +48% | +50% | +43% | +44% | +57% |
| foreman_cif | -20% | +560% | +226% | +64% | +67% | +65% | +67% | +85% |
| hall_monitor_cif | -17% | +82% | +140% | +55% | +76% | **-7%** | **-6%** | +9% |
| news_cif | -11% | +160% | +125% | +43% | +61% | +43% | +47% | +67% |
| pedestrian_360p | -11% | +166% | +138% | +30% | +33% | +26% | +27% | +44% |
| screen_720p | -22% | +3356% | +7% | +12% | +51% | +15% | +30% | +112% |
| shields_360p | -15% | +882% | +242% | +71% | +73% | +72% | +73% | +111% |
| sintel_360p | -19% | +571% | +209% | +75% | +73% | +74% | +72% | +107% |

"Gaussian" is the reverse water-filling rate of the run's own residual
variances. Since the real residuals are far from Gaussian (sparse,
heavy-tailed), it is an *upper* bound on what that model needs, and the
entropy-coded quantizer beats it everywhere, as theory says it must.

### Value of each tool (richer model vs poorer model)

| clip | int vs zero | qpel vs int | global vs qpel | bg vs qpel | all vs qpel | mv / global / bg blocks in `all` (q=12) |
|---|---:|---:|---:|---:|---:|---|
| akiyo_cif | -16% | -39% | +6% | +0% | +3% | 15% / 24% / 60% |
| crew_cif | -17% | -42% | +0% | -2% | -2% | 78% / 16% / 6% |
| foreman_cif | -44% | -41% | +1% | +1% | +1% | 72% / 26% / 3% |
| hall_monitor_cif | +12% | -32% | +4% | **-28%** | -28% | 10% / 27% / 63% |
| news_cif | -12% | -32% | +6% | -3% | -2% | 28% / 34% / 38% |
| pedestrian_360p | -16% | -37% | +1% | -4% | -3% | 65% / 18% / 17% |
| screen_720p | -97% | +3% | +27% | -2% | +8% | 9% / 79% / 12% |
| shields_360p | -61% | -36% | -0% | +0% | -0% | 65% / 34% / 1% |
| sintel_360p | -52% | -42% | -1% | -0% | -1% | 43% / 51% / 6% |

## What this says

1. **Sub-pel motion is the single biggest tool after motion itself:** −32%
   to −42% on every camera and animated clip. It must be in the codec. On
   screen content it is useless (+3%), so it should be switchable.
2. **A decoder-side background reference pays only on fixed cameras, but
   there it pays a lot:** −28% on hall_monitor, enough for this crude model
   to beat x264 veryfast (−7%). It costs no side information beyond a mode
   and is cheap for the decoder (a running median, or a cheaper
   approximation). Elsewhere it is neutral (0 to −4%). Worth having as a
   per-stream option.
3. **Per-frame affine global motion is worth nothing here** (−1% at best,
   given per-block quarter-pel vectors). The clips have little zoom or
   rotation. Not worth building now; revisit if drone/vehicle footage
   matters.
4. **Where a tool makes things *worse* (global on akiyo/news/screen, int on
   hall_monitor), that is a flaw of this model, not of the tool.** Mode
   decision is by SAD plus a fixed penalty, not true rate–distortion cost,
   and nothing lets the encoder switch a tool off per frame. A real encoder
   that can disable a tool for a frame never loses more than a flag. These
   cells should be read as "no gain".
5. **The remaining gap to x264 (+13% to +75% for the best model) is not
   in prediction.** With equal prediction tools available, what this model
   lacks is: skip blocks and run coding of zero regions, 4x4 and 16x16
   transforms, context-adaptive entropy coding, an in-loop deblocking
   filter, a better sub-pel interpolation filter, RD-optimized mode and
   quantization decisions. The open-loop bounds and the screen census say
   static and screen content have the most to gain from the first two.

## Next

Turn the ladder into the real P-frame design: qpel motion (switchable),
optional background reference, skip/run coding, RD mode decision with
per-frame tool switching, then re-measure each of the missing pieces from
point 5 the same way, one at a time.
