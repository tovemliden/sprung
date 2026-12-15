# sprung: design notes

Status: **phase 1a** done (intra-only codec v0 works end to end); strategy study, rate bounds, first Lean proofs, the closed-loop prediction ladder ([ladder.md](ladder.md)), multi-frame prediction ([series-prediction.md](series-prediction.md)) and motion-model and motion-coding studies ([motion-models.md](motion-models.md)) done. Everything below
the "Decisions" heading is a proposal backed by the measurements in
[phase0-results.md](phase0-results.md), not a frozen spec.

## Deployment requirements (2026-12-15, from the project owner)

These supersede the earlier assumptions in the table below where they
differ:

| | |
|---|---|
| Source | Fixed Axis cameras; a fixed region of interest, perspective-corrected (warped) on the camera |
| Frames | 1024x1024, at most 25 fps, typically 10 fps |
| **Encoder location** | **On the camera** (ARM SoC), not on x86 servers. AVX-512/AMX apply only to receivers |
| Latency | Below 50 ms end to end, preferably |
| Network | Datacenter / LAN: low loss, fast links |
| Return path | Always: every receiver can acknowledge and report back to the sender |
| Bandwidth goal | Total volume/cost across many streams (links are not narrow, so per-frame size spikes matter little for latency) |
| Consumers | Humans watching, and vision models on the receiver; receivers are strong |
| Colour | Mostly wood: colours outside the wood range need little colour depth, but must still decode as non-wood (`docs/objective.md`) |
| Learning | No decoder-side (online) learning: drift, loss and late-join risks. Offline-trained tables shipped with the decoder are allowed |

## Original goals and constraints

| | |
|---|---|
| Purpose | Turn a live series of raw frames into a low-bitrate stream, as cheaply as possible on CPU |
| Workload | **Many small streams** per server (360p–720p); cost per stream is the metric |
| Decoder | **Ours.** Runs on mixed/unknown platforms (x86, ARM, possibly WASM), so it must stay simple and portable |
| Encoder | Written from scratch in Rust, no C codec dependencies |
| Trade-off | **Balanced:** roughly x264 `veryfast` compression at a fraction of its CPU cost |
| Quality | Typical H.264 streaming quality (x264 CRF ~23 range); 8-bit 4:2:0 only |
| Latency | Live: no frame reordering (no B-frames), one frame in, one packet out |
| Input | YUV 4:2:0 (I420/NV12) and RGB/BGRA (converted internally) |
| Hardware | AVX-512 and AMX are fast paths; scalar (and later AVX2/NEON) fallbacks are required |

## Decisions (proposed)

### 1. A custom bitstream, not H.264/HEVC/AV1

Because we control the decoder, we are not bound to a standard. That buys:

* **Encoder-friendly tools.** We pick tools whose *encoder* search vectorizes
  well (e.g. 64-pixel-wide strips for motion search, see SAD results) and skip
  tools that cost the encoder a lot for small gains.
* **A simple decoder.** A handful of block sizes, one transform family, one
  entropy coder: easy to port to NEON/WASM and to verify.
* **No patent-pool codec** to license (H.264/HEVC). The building blocks we use
  are decades-old and well understood.

Cost: no off-the-shelf players, and we must build our own conformance tests.
If interoperability is ever needed, a transcoding gateway or a later H.264
bitstream writer can be added; the analysis code (motion search, mode
decision) would carry over.

### 2. Classic hybrid block codec

Block motion compensation + integer DCT + quantization + adaptive entropy
coding. This is the toolbox all mainstream codecs share, and it decodes
cheaply. A neural (learned) codec was considered and rejected for now: it
would make the **decoder** heavy, which conflicts with mixed/unknown receivers.

Starting toolset (to be validated in phase 1):

* I- and P-frames only; long-term reference for static scenes later.
* 16x16 macroblocks with 8x8 sub-partitions; skip blocks (critical for
  screen-like and static content).
* Quarter-pel luma motion, bilinear or short separable filter (cheap to decode).
* Integer 8x8 (and 4x4) DCT approximation with an **exact** integer inverse;
  the decoder and the encoder's reconstruction must match bit-for-bit.
* Simple in-loop deblocking filter (strength TBD by measurement).
* Entropy coding: candidates are an adaptive multi-symbol range coder (as in
  AV1/Daala) and interleaved rANS (SIMD/WASM-friendly decoding). Pick by
  measuring bits *and* encoder/decoder speed in phase 1.

### 3. Where AVX-512 and AMX go

* **AVX-512 everywhere data-parallel:** motion search (SAD/SATD), sub-pel
  interpolation, residual/transform/quantization, deblocking, RGB→YUV.
* **AMX only on the encoder side, only where bit-exactness is not required.**
  The forward transform qualifies (only its quantized output is coded; the
  encoder reconstructs with the exact integer inverse). So does mode-decision
  analysis (e.g. batched cost estimation, possibly a small learned model for
  mode or rate prediction), which never touches the bitstream.
* **Batch across streams.** One 360p frame is only 5,400 8x8 blocks; AMX tiles
  want large batches. A process serving many streams can pool blocks from
  several streams into one AMX call.

What phase 0 showed (details in [phase0-results.md](phase0-results.md)):

* Transforms are cheap: < 0.5% of one core per 360p30 stream with AVX2/AVX-512.
  AMX-BF16 is ~1.6x faster than AVX-512 when compute-bound, but this stage is
  not where the time goes. **AMX is not a reason to choose one codec format
  over another.**
* Motion search dominates. A brute-force ±8 search costs 3.1% of a core per
  stream even with AVX-512, already a third of x264 `veryfast`'s entire budget
  (~9% of a core). We need predictive search (few candidates) on the
  AVX-512-friendly 4-macroblock layout.
* AVX-512 helps only when data is laid out for it: per-block SAD was *slower*
  with AVX-512 than AVX2; a 64-pixel-wide strip was 2.2x faster than that.

## Targets

Reference: single-thread x264 at 640x360 (see results). `veryfast` ≈ 330 fps
≈ 9% of a core per 360p30 stream.

* **Milestone A** (first end-to-end codec): within 1.5x of x264 `veryfast`
  bitrate at equal PSNR-Y, at ≥ 1,000 fps (≤ 3% of a core) per 360p stream.
* **Milestone B:** reach `veryfast` bitrate parity at the same speed.

## Roadmap

0. ✅ Kernel benchmarks and baselines ([results](phase0-results.md)).
1. ✅ **Codec skeleton (1a):** I-frames with transform + quant + adaptive
   binary range coder, bit-exact decoder, `sprung eval` and an x264 BD-rate
   harness ([results](phase1-intra.md)). Still open: compare a multi-symbol
   range coder / rANS against the binary coder on bits and speed.
2. P-frames: predictive motion search on 4-MB strips, skip blocks, sub-pel.
3. Rate control for live streams (CBR/VBV-like, per-frame budget).
4. AVX-512 / AMX fast paths for the hot spots found by profiling; cross-stream
   batching.
5. Input conversion (RGB/BGRA → YUV 4:2:0), packetization/transport API,
   fallback ISA coverage (NEON, WASM decoder).

## How decisions are made

Open engineering choices (entropy coder, transport, block sizes, filters) are
settled by measurement against the targets above, not by preference. Each
gets candidates, a benchmark in this repo, and a short write-up of the result.

Where theory applies, we compute model-based rate bounds for our content and
measure the distance of real encoders from them ([bounds.md](bounds.md)); the
mathematical steps are machine-checked in Lean ([proofs/](../proofs/README.md)).
The parts of the toolset above that came from H.264/HEVC convention (8x8
blocks, intra modes, macroblocks) are provisional until measured; the
[strategy study](strategy-study.md) and the bounds are that measurement.

## Open questions

* **Transport** (TCP/WebSocket, QUIC, plain UDP with our own framing): to be
  decided by a benchmark of latency, overhead and loss behaviour on our own
  streams (roadmap step 5). Error resilience (intra refresh vs. keyframes)
  depends on the outcome.
* License (not chosen yet; until then the code is all rights reserved).
