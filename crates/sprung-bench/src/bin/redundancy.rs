//! Temporal-redundancy census: which share of 16x16 luma blocks each
//! prediction strategy could cover, per clip. Strategy-agnostic upper bounds,
//! measured on source frames (no coding loss).
//!
//! `cargo run --release -p sprung-bench --bin redundancy -- clip.y4m ...`
//!
//! Each block of frames 1.. is put in the first category it satisfies:
//! 1. unchanged:  SAD vs the same block in the previous frame <= T_SAME/pixel
//! 2. exact copy: some displacement within +-R has SAD == 0 (scrolls, moved windows)
//! 3. background: SAD vs a per-pixel median of the last 15 frames <= T_SAME/pixel
//!    (uncovered background a long-term reference would hold)
//! 4. motion:     best displacement within +-R has SAD <= T_GOOD/pixel
//! 5. new:        everything else (needs real residual / intra coding)

#![allow(clippy::needless_range_loop)]

use sprung::Frame;
use sprung::y4m::Y4mReader;
use sprung_kernels::cpu::features;
use sprung_kernels::sad::sad16x16_for;
use std::fs::File;
use std::io::BufReader;

const R: isize = 16;
const T_SAME: u32 = 2; // mean |diff| per pixel: around camera-noise level
const T_GOOD: u32 = 6;
const BG_WINDOW: usize = 15;

fn main() {
    let sad = sad16x16_for(features().best());
    println!(
        "| clip | size | unchanged | exact copy | background | motion | new | mean SAD/px of new |"
    );
    println!("|---|---|---:|---:|---:|---:|---:|---:|");
    for path in std::env::args().skip(1) {
        let mut rd = Y4mReader::new(BufReader::new(File::open(&path).unwrap())).unwrap();
        let mut frames: Vec<Frame> = Vec::new();
        while let Some(b) = rd.next_frame().unwrap() {
            frames.push(Frame::from_i420(rd.width, rd.height, &b));
        }
        let (w, h) = (frames[0].y.width, frames[0].y.height);
        let mut cnt = [0u64; 5];
        let mut new_sad = 0u64;
        for t in 1..frames.len() {
            let cur = &frames[t].y;
            let prev = &frames[t - 1].y;
            // Background model: per-pixel median of up to BG_WINDOW past frames.
            let lo = t.saturating_sub(BG_WINDOW);
            let mut bg = vec![0u8; w * h];
            let mut v = Vec::with_capacity(BG_WINDOW);
            for i in 0..w * h {
                v.clear();
                v.extend(frames[lo..t].iter().map(|f| f.y.data[i]));
                v.sort_unstable();
                bg[i] = v[v.len() / 2];
            }
            for by in (0..h).step_by(16) {
                for bx in (0..w).step_by(16) {
                    let o = by * w + bx;
                    let blk = &cur.data[o..];
                    if sad(blk, w, &prev.data[o..], w) <= T_SAME * 256 {
                        cnt[0] += 1;
                        continue;
                    }
                    let mut best = u32::MAX;
                    for dy in -R..=R {
                        for dx in -R..=R {
                            let (x, y) = (bx as isize + dx, by as isize + dy);
                            if x < 0 || y < 0 || x + 16 > w as isize || y + 16 > h as isize {
                                continue;
                            }
                            let q = y as usize * w + x as usize;
                            best = best.min(sad(blk, w, &prev.data[q..], w));
                        }
                    }
                    let cat = if best == 0 {
                        1
                    } else if sad(blk, w, &bg[o..], w) <= T_SAME * 256 {
                        2
                    } else if best <= T_GOOD * 256 {
                        3
                    } else {
                        new_sad += best as u64;
                        4
                    };
                    cnt[cat] += 1;
                }
            }
        }
        let total: u64 = cnt.iter().sum();
        let pct = |c: u64| 100.0 * c as f64 / total as f64;
        let name = std::path::Path::new(&path)
            .file_stem()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        println!(
            "| {name} | {}x{} | {:.1}% | {:.1}% | {:.1}% | {:.1}% | {:.1}% | {:.1} |",
            frames[0].width,
            frames[0].height,
            pct(cnt[0]),
            pct(cnt[1]),
            pct(cnt[2]),
            pct(cnt[3]),
            pct(cnt[4]),
            if cnt[4] > 0 {
                new_sad as f64 / cnt[4] as f64 / 256.0
            } else {
                0.0
            }
        );
    }
}
