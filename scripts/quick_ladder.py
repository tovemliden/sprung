#!/usr/bin/env python3
"""Fast ladder iteration: model-codec predictor sets vs the first one, on a
few frames, no x264. BD-rate on PSNR-Y with total bits (coefficients + side
information), plus side-information share and encoder seconds of the model
(unoptimized; only relative times mean anything).

Usage: scripts/quick_ladder.py [--frames N] [--qs 5,9,16,27] --preds a,b,c clip.y4m ...
"""
import argparse, json, math, os, subprocess, sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rd import bd_rate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def job(a):
    clip, preds, qs, frames = a
    exe = os.path.join(ROOT, "target", "release", "ladder")
    out = subprocess.run([exe, clip, preds, qs, str(frames)], check=True, capture_output=True, text=True).stdout
    return os.path.splitext(os.path.basename(clip))[0], [json.loads(l) for l in out.splitlines()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--qs", default="5,9,16,27")
    ap.add_argument("--preds", required=True)
    ap.add_argument("clips", nargs="+")
    a = ap.parse_args()
    subprocess.run(["cargo", "build", "--release", "-q", "-p", "sprung-bench", "--bin", "ladder"], cwd=ROOT, check=True)
    with Pool(4) as pool:
        res = pool.map(job, [(c, a.preds, a.qs, a.frames) for c in a.clips])
    preds = a.preds.split(",")
    base, others = preds[0], preds[1:]
    rows = {}
    print(f"BD-rate vs `{base}` (PSNR-Y, total bits; {a.frames} frames, q = {a.qs})\n")
    print("| clip | " + " | ".join(f"`{p}`" for p in others) + " |")
    print("|---|" + "---:|" * len(others))
    for name, runs in res:
        curve = {}
        for r in runs:
            curve.setdefault(r["pred"], []).append(((r["coef_bits"] + r["side_bits"]) * 30 / 1000, 10 * math.log10(255**2 / r["mse"][0])))
            rows.setdefault(r["pred"], []).append(r)
        print(f"| {name} | " + " | ".join(f"{bd_rate(curve[base], curve[p]):+.0f}%" for p in others) + " |")
    print("\n| set | side info share of bits | relative encoder time |")
    print("|---|---:|---:|")
    t0 = sum(r["secs"] for r in rows[base])
    for p in preds:
        rs = rows[p]
        side = sum(r["side_bits"] for r in rs) / sum(r["side_bits"] + r["coef_bits"] for r in rs)
        print(f"| `{p}` | {100 * side:.0f}% | {sum(r['secs'] for r in rs) / t0:.1f}x |")


if __name__ == "__main__":
    main()
