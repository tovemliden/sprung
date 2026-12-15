# On-camera ROI streams: baselines

Deployment case (see `DESIGN.md`, "Deployment requirements"): a fixed,
perspective-warped region of interest, 1024×1024, about 10 fps, encoded on
the camera, sent over a LAN, under 50 ms end to end. Bitrate matters as total
volume across many streams.

No real footage was available, so the test material is a proxy: three public
fixed-camera 1080p25 clips (Xiph `pedestrian_area`, `rush_hour`, `station2`),
perspective-warped with ffmpeg (cubic) to 1024×1024 at 10 fps, 60 frames each.
Reproduce with `scripts/roi_baselines.py media/roi/*.y4m`.

## Methods

* **JPEG per frame** (Pillow / libjpeg-turbo, 4:2:0), quality 20–90.
* **Tiled JPEG:** 64×64 tiles; a tile is re-sent only when its mean absolute
  difference to the receiver's cached tile exceeds T (0.5–5 levels). Two
  costs: every tile as a full JPEG, and "shared headers" (entropy-coded
  payload only, as if headers and tables were sent once).
* **x264** `ultrafast` and `veryfast`, `zerolatency`, P-frames only.
* **Model codec** (`ladder`): `mvp:none` (quarter-pel motion), `bg`
  (decoder-built background frame), `mvp:none@aif` (trained interpolation).

## Results

BD-rate against JPEG per frame, PSNR-Y (negative = fewer bits):

| clip | tiled JPEG, full tiles | tiled JPEG, shared headers | x264 ultrafast | x264 veryfast | model `mvp:none` | model `bg` | model `@aif` |
|---|---:|---:|---:|---:|---:|---:|---:|
| pedestrian_area | +236% | +0% | −33% | −69% | −37% | −37% | −41% |
| rush_hour | +270% | +5% | −11% | −64% | −50% | −51% | −60% |
| station2 | +208% | +3% | −58% | −89% | −83% | −77% | −81% |

At about 40 dB PSNR-Y (station2): JPEG ≈ 5,000 kbit/s, x264 veryfast ≈ 500,
model ≈ 750.

## Findings

1. **Tiling saves nothing on camera footage.** Sensor noise changes nearly
   every tile by more than a level from frame to frame (station2: 100% of
   tiles sent even at T = 3). Thresholds high enough to skip tiles leave
   stale tiles and lose quality as fast as they save bits. With per-tile
   JPEG headers it costs 2–3× more. Tiling only pays on noise-free content
   (screens, rendered) or with a denoiser in front.
2. **Inter-frame prediction is worth 3–10× in bitrate** over JPEG on this
   content: 64–89% fewer bits for x264 veryfast, 37–83% for the model codec.
   That is the lever, not tiles.
3. **The model codec sits between x264 ultrafast and veryfast,** closest to
   veryfast on the most static clip. The remaining gap is the residual-coding
   pieces listed in `motion-models.md`.
4. The background frame did not help these clips (60 frames is too short to
   build a clean background, and traffic covers it). On hall_monitor it gave
   −28%; it needs testing on longer footage.

Open: CPU cost on the camera's Cortex-A53 (no hardware here; x86 timings only),
and how the camera-side warp's interpolation (nearest vs bilinear/cubic)
affects bits: nearest-neighbour warping adds aliasing that flickers between
frames and costs a predictive codec bits.
