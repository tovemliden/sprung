//! Kernel micro-benchmarks: `cargo run --release -p sprung-bench`.
//!
//! Single-threaded. Reports per-call cost and what it means for one
//! 640x360 @ 30 fps stream, the "many small streams" target.

use sprung_kernels::cpu::Isa;
use sprung_kernels::cpu::features;
use sprung_kernels::dct::{Block, Coeffs, FdctImpl, fdct8x8_reference};
use sprung_kernels::sad::{sad16x16_for, sad16x16_x4_for};
use std::hint::black_box;
use std::time::Instant;

const W: usize = 640;
const H: usize = 360;
const FPS: f64 = 30.0;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn u8(&mut self) -> u8 {
        (self.next() >> 32) as u8
    }
}

/// Best-of-`reps` nanoseconds per unit, each rep running >= ~100 ms.
fn time_ns(units_per_call: usize, mut f: impl FnMut()) -> f64 {
    let mut calls = 1usize;
    loop {
        let t = Instant::now();
        for _ in 0..calls {
            f();
        }
        if t.elapsed().as_millis() >= 100 {
            break;
        }
        calls *= 2;
    }
    (0..9)
        .map(|_| {
            let t = Instant::now();
            for _ in 0..calls {
                f();
            }
            t.elapsed().as_nanos() as f64 / (calls * units_per_call) as f64
        })
        .fold(f64::INFINITY, f64::min)
}

fn bench_sad(rng: &mut Rng) {
    // Reference/current frames with a margin for search.
    let stride = W + 64;
    let cur: Vec<u8> = (0..stride * (H + 64)).map(|_| rng.u8()).collect();
    let refr: Vec<u8> = (0..stride * (H + 64)).map(|_| rng.u8()).collect();
    // Full search +-8 around each macroblock: 17x17 = 289 candidates.
    let range = 8usize;
    let mbs: Vec<usize> = (0..H / 16)
        .flat_map(|by| (0..W / 16).map(move |bx| (32 + by * 16) * stride + 32 + bx * 16))
        .collect();
    let cands = (2 * range + 1).pow(2);
    let mbs_per_frame = W.div_ceil(16) * H.div_ceil(16);

    println!("\n## SAD 16x16 (full search +-{range}: {cands} candidates per macroblock)");
    println!(
        "| isa | ns/SAD | Gpix/s | full-search ms per 360p frame | % of one core per 360p30 stream |"
    );
    println!("|---|---:|---:|---:|---:|");
    // AMX has no SAD instruction, so it is not listed.
    let isas: Vec<Isa> = features()
        .available()
        .into_iter()
        .filter(|&i| i != Isa::Amx)
        .collect();
    for &isa in &isas {
        let f = sad16x16_for(isa);
        let name = format!("{} (1 MB/call)", isa.name());
        let ns = time_ns(mbs.len() * cands, || {
            let mut acc = 0u32;
            for &p in &mbs {
                for dy in 0..=2 * range {
                    for dx in 0..=2 * range {
                        let q = p - range * stride - range + dy * stride + dx;
                        acc = acc.wrapping_add(f(&cur[p..], stride, &refr[q..], stride));
                    }
                }
            }
            black_box(acc);
        });
        let frame_ms = ns * (mbs_per_frame * cands) as f64 / 1e6;
        println!(
            "| {name} | {ns:.2} | {:.1} | {frame_ms:.2} | {:.1}% |",
            256.0 / ns,
            frame_ms * FPS / 10.0
        );
    }
    // Four adjacent macroblocks per call, same candidate vector.
    let strips: Vec<usize> = mbs.iter().copied().step_by(4).collect();
    for &isa in &isas {
        let f = sad16x16_x4_for(isa);
        let name = format!("{} (4 MBs/call)", isa.name());
        let ns = time_ns(strips.len() * 4 * cands, || {
            let mut acc = 0u32;
            for &p in &strips {
                for dy in 0..=2 * range {
                    for dx in 0..=2 * range {
                        let q = p - range * stride - range + dy * stride + dx;
                        let s = f(&cur[p..], stride, &refr[q..], stride);
                        acc = acc.wrapping_add(s[0] ^ s[1] ^ s[2] ^ s[3]);
                    }
                }
            }
            black_box(acc);
        });
        let frame_ms = ns * (mbs_per_frame * cands) as f64 / 1e6;
        println!(
            "| {name} | {ns:.2} | {:.1} | {frame_ms:.2} | {:.1}% |",
            256.0 / ns,
            frame_ms * FPS / 10.0
        );
    }
}

fn bench_fdct(rng: &mut Rng, batch: usize, label: &str) {
    // 8x8 blocks in one 360p 4:2:0 frame (luma + chroma).
    let blocks_per_frame = W * H * 3 / 2 / 64;
    let src: Vec<Block> = (0..batch)
        .map(|_| {
            // Residual-like: small differences, occasional large ones.
            std::array::from_fn(|_| {
                let r = rng.next();
                let mag = if r & 15 == 0 { 255 } else { 32 };
                ((r >> 8) % (2 * mag + 1)) as i16 - mag as i16
            })
        })
        .collect();
    let refs: Vec<[f64; 64]> = src.iter().map(fdct8x8_reference).collect();
    let mut dst: Vec<Coeffs> = vec![[0.0; 64]; src.len()];

    println!("\n## Forward 8x8 DCT, batch of {batch} blocks ({label})");
    println!(
        "| impl | ns/block | Mblocks/s | max abs err | ms per 360p frame | % of one core per 360p30 stream |"
    );
    println!("|---|---:|---:|---:|---:|---:|");
    for imp in FdctImpl::ALL {
        if !imp.supported() {
            continue;
        }
        let f = imp.func();
        let ns = time_ns(src.len(), || {
            f(black_box(&src), &mut dst);
            black_box(&dst);
        });
        let err = dst
            .iter()
            .zip(&refs)
            .flat_map(|(y, r)| y.iter().zip(r).map(|(a, b)| (*a as f64 - b).abs()))
            .fold(0.0, f64::max);
        let frame_ms = ns * blocks_per_frame as f64 / 1e6;
        println!(
            "| {} | {ns:.2} | {:.1} | {err:.3} | {frame_ms:.3} | {:.2}% |",
            imp.name(),
            1e3 / ns,
            frame_ms * FPS / 10.0
        );
    }
}

fn main() {
    let f = features();
    println!("# sprung kernel benchmarks (single thread)");
    println!("features: {f:?}; best = {}", f.best().name());
    let mut rng = Rng(0x5eed);
    bench_sad(&mut rng);
    bench_fdct(&mut rng, 256, "L1/L2-resident: compute-bound");
    bench_fdct(
        &mut rng,
        W * H * 3 / 2 / 64,
        "one whole 360p 4:2:0 frame: memory-bound",
    );
}
