# Handover: continue on the owner's own computer

Cloud sessions cannot reach the cameras, which are on the owner's local network.
This handover is for a Claude Code session started locally, on a computer that
can reach them.

## Rules that carry over

* **This repository is public.** Never commit secrets, camera credentials,
  internal addresses or code from the owner's private projects (for example
  Sentinel Edge). Credentials stay in environment variables on the local
  machine. Never ask for them in chat.
* **Start by gathering information and asking clarifying questions.** Confirm
  the task before acting.
* **Decide by measurement, not assumption.** Keep the design general, derived
  from the objective (`docs/objective.md`), not tuned to one scene.
* **Don't disturb what's running.** Check state read-only. Ask before stopping,
  replacing or reconfiguring anything on a camera.
* Work on branch `claude/bold-turing-06ct10`. Commit and push there.

## Where the project stands

Read these first, in order:

1. `docs/DESIGN.md`: goals, and the deployment requirements (on-camera
   encoder, 1024×1024 ROI at ~10 fps, under 50 ms from sensor to data sent,
   LAN, return path).
2. `docs/objective.md`: the scoring every choice is judged by (bits,
   colour-weighted distortion, encoder work).
3. `docs/gap.md`: where bits and work go. Motion search was 91% of the work;
   overhead per block is the largest bit loss.
4. `docs/motion-cost.md`: cheaper motion. A fast candidate search costs 0%
   bits at 10× less work. Adding a parabolic sub-pel step costs +9% bits at 34×
   less work.

All numbers so far are **operation counts on x86, not camera timings**. The
budget question can only be answered on the camera.

## Target hardware (from public datasheets)

AXIS M2036-LE and M3085-V: Ambarella CV25 SoC, quad Cortex-A53 (up to ~1 GHz),
NEON, 1 GB RAM, AXIS OS 12. Apps are deployed as ACAP packages (`.eap`) built
with Docker. The owner's earlier spike already has a working build and deploy
flow to copy the method from (not the code). The spike's own pipeline spends
about 34 ms on the warp and 25 ms on JPEG per frame on one core.

## Tasks

1. **Check the cameras** (the owner will name the addresses). For each one:
   * Is it reachable?
   * Is the earlier test app still installed and running? Use its health or
     metrics endpoint and the VAPIX application list.
   * Which AXIS OS version is it on?
   * Read-only checks only. Report before doing anything else.
2. **Agree how to run a benchmark binary on the camera** with the owner. On
   AXIS OS 12 that is most likely an ACAP package; shell access may be
   restricted. Don't assume.
3. **Build an aarch64 camera benchmark** from this repository. Add NEON
   kernels where `sprung-kernels` has only scalar fallbacks (16×16 SAD,
   bilinear interpolation, 8×8 DCT). Then time, per 1024×1024 frame on one
   core, using the same synthetic or recorded frames:
   * full ±16 search, the fast candidate search, and fast + parabola (see
     `crates/sprung-bench/src/bin/ladder.rs`, options `@fast` and `@fastp`);
   * the quarter-pel interpolation step;
   * forward and inverse 8×8 transforms, and quantization;
   * an entropy-coding pass at a realistic symbol count (`docs/gap.md` lists
     symbols per frame).

   Also compare the scalar and NEON versions.
4. **Report the timings against the budget:** under 50 ms in total, of which
   the warp currently takes ~34 ms. Recommend which motion option fits. Say
   whether the warp itself should be optimised first.

## Open items after that

* A sub-pel option between the interpolation step and the parabola, e.g. the
  parabola plus one check of its neighbours.
* A cheap skip for unchanged blocks, to cut the overhead per block.
* Context modelling for coefficients (about 5% of bits, nearly free).
* Real footage from the cameras, kept out of this repo, to replace the wood
  colour range and the proxy clips.
