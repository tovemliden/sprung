# sprung

A minimal, fast video encoder in Rust for live streams: turn a series of raw
frames into a low-bitrate stream, cheaply enough to run many streams per CPU.

**Status: early.** An intra-only codec (bitstream v0: encoder + bit-exact
decoder) works end to end; inter prediction is next.

* [docs/DESIGN.md](docs/DESIGN.md): goals, proposed format, roadmap
* [docs/phase0-results.md](docs/phase0-results.md): kernel benchmarks and x264/x265 baselines
* [docs/phase1-intra.md](docs/phase1-intra.md): intra codec vs x264 all-intra (BD-rate)
* [docs/strategy-study.md](docs/strategy-study.md): redundancy census, transform choice, receiver-side strategies per content type
* [docs/bounds.md](docs/bounds.md): model-based rate bounds vs x264
* [proofs/](proofs/README.md): Lean proofs (water-filling, entropy bound, transform arithmetic)

## Layout

```
crates/sprung           the codec: encoder, decoder, y4m I/O, `sprung` CLI
crates/sprung-kernels   SAD and forward DCT kernels: scalar, AVX2, AVX-512, AMX (runtime dispatch)
crates/sprung-bench     kernel micro-benchmarks
scripts/baseline.sh     single-thread x264/x265 reference numbers on test clips
scripts/compare_intra.py  BD-rate of sprung vs x264 all-intra
scripts/strategy_study.py receiver-side resolution / frame-rate strategies (x264 proxy)
scripts/bounds_study.py   x264 vs model rate bounds
proofs/                 Lean 4 proofs
```

## Running

```sh
cargo test
cargo run --release -p sprung-bench
cargo run --release -p sprung -- eval media/foreman_cif.y4m --qp 22,27,32,37
```

Test clips are not committed. Fetch e.g. `foreman_cif.y4m` and `akiyo_cif.y4m`
from <https://media.xiph.org/video/derf/> into `media/`, then run
`scripts/baseline.sh`.

AMX is used only when the CPU supports it and Linux grants tile state
(`arch_prctl(ARCH_REQ_XCOMP_PERM)`); every kernel has a scalar fallback.

## License

Not chosen yet.
