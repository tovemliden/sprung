# The objective

Every design choice in Sprung is judged by one number per coded frame:

    J = R + λ·D + μ·C        subject to: causal (past frames only), C ≤ C_max

| term | meaning | unit |
|---|---|---|
| R | coded size of the frame: coefficients, flags, motion and modes, headers | bits |
| D | colour-weighted distortion (below) | squared error per luma pixel |
| C | encoder work on the target CPU | operations per frame |
| λ | trade between bits and quality; sweeping it gives the rate–quality curve | |
| μ | price of CPU work in bits; high, because the camera's CPU is the scarce resource | |
| C_max | hard limit: the frame must be encoded within the latency budget (< 50 ms end to end) | |

Causal means the encoder may only use frames the receiver already has:
nothing waits for a future frame.

## Rate R

R counts what a real decoder would have to receive. In particular,
probabilities used by the entropy coder are not free: they are either fixed
tables shipped with the decoder, or learned from data both ends have already
decoded, and the bits spent while they are still poor are counted. (The model
codec used in the earlier studies took its probabilities from the whole clip
for free; `docs/gap.md` measures what that hid.)

## Distortion D

From the project owner's requirements: decoded frames are watched by people
and analysed by vision models on the receiver. The content is mostly wood.
Colours that never occur in wood (of any species or age) need not be
reproduced exactly, but a non-wood colour must still decode as clearly
non-wood. "Low resolution" for such colours means fewer colour levels (depth),
not fewer pixels.

    D = [ Σ_Y e²  +  w_c · ( Σ_in (e_Cb² + e_Cr²)  +  Σ_out d_out ) ] / N_Y

* Brightness (Y): plain squared error per pixel.
* Colour inside the wood range: plain squared error of Cb and Cr per chroma
  sample, weighted by `w_c`.
* Colour outside the wood range (`d_out` per chroma sample):
  * 0 if the decoded colour lies in the same cell of a coarse grid
    (`OUT_STEP` = 32 code values, 8 levels per axis) as the original;
  * the plain squared error if it lies in another cell but still outside the
    wood range;
  * the squared error, but at least one full grid step squared, if it decodes
    as a wood colour.
* The range is decided by the original pixel's colour.

Reported as weighted PSNR: `10·log10(255² / D)`.

### Settings (provisional, easy to change)

| setting | value | why |
|---|---|---|
| `w_c` (`CHROMA_WEIGHT`) | 0.25 | colour detail matters less than brightness for both viewers and most vision models |
| `OUT_STEP` | 32 (8 levels per axis) | "extreme colours can have low depth" |
| wood range | CIELAB chroma C* ≤ 10 (any hue: greys, weathered or stained wood), or hue angle 20°–100° (red-orange to yellow) with C* ≤ 50 | published wood colorimetry: L* about 36–79 across 97 tropical species, with hue tied to lightness [1]; pale woods sit near a* 4, b* 15 (yellowish) |
| colour conversion | BT.601 limited range → sRGB → CIELAB (D65) | the test clips are BT.601; to be replaced by the camera's actual matrix |

The wood range should be replaced by measurements from real footage, covering
every species, age and defect the system sees (including blue stain, which is
greyish-blue and falls under the near-neutral rule only while it is faint).

## Work C

Operations per frame, counted in the model codec rather than timed, since no
camera is available here (`docs/gap.md` lists the per-operation estimates).
Counts are scalar operations; NEON on the camera's Cortex-A53 cores executes
8–16 of the byte-wide ones per instruction.

## Where it is implemented

`crates/sprung-bench/src/gap.rs`: the distortion (`Gap::weighted_mse`), the
wood range (`in_wood_range`), honest adaptive rates, and the quantizer bound.
`ladder` prints them as the `gap` field of every result.

[1] Nishino, Janin, Chanson et al., colorimetry of 97 French Guiana wood
species, Wood Science and Technology, doi:10.1007/BF00521867.
