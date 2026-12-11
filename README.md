# sprung

A minimal, fast video encoder in Rust for live streams: turn a series of raw
frames into a low-bitrate stream, cheaply enough to run many streams per CPU.

**Status: early research (phase 0).** No encoder yet. The repo currently has
benchmarked SIMD/AMX kernels and baselines that inform the format choice:

* [docs/DESIGN.md](docs/DESIGN.md): goals, proposed format, roadmap
* [docs/phase0-results.md](docs/phase0-results.md): kernel benchmarks and x264/x265 baselines

## Layout

```
crates/sprung-kernels   SAD and forward DCT kernels: scalar, AVX2, AVX-512, AMX (runtime dispatch)
crates/sprung-bench     kernel micro-benchmarks
scripts/baseline.sh     single-thread x264/x265 reference numbers on test clips
```

## Running

```sh
cargo test
cargo run --release -p sprung-bench
```

Test clips are not committed. Fetch e.g. `foreman_cif.y4m` and `akiyo_cif.y4m`
from <https://media.xiph.org/video/derf/> into `media/`, then run
`scripts/baseline.sh`.

AMX is used only when the CPU supports it and Linux grants tile state
(`arch_prctl(ARCH_REQ_XCOMP_PERM)`); every kernel has a scalar fallback.

## License

Not chosen yet.
