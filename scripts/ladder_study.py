#!/usr/bin/env python3
"""Closed-loop prediction-tool ladder vs x264 (see crates/sprung-bench/src/bin/ladder.rs).

For each clip: x264 veryfast and medium P-frame RD points (PSNR-Y, kbit/s),
and the model codec for each predictor set over a sweep of quantizer steps.
Prints BD-rates on PSNR-Y (total bits incl. side info):
  table 1: each model vs x264 veryfast   (negative = model needs fewer bits)
  table 2: value of each tool             (negative = the tool saves bits)
Clips run in parallel (one process per clip).

Usage: scripts/ladder_study.py [--series] clip.y4m ...
  --series: the multi-frame ("delta from a series") predictor sets, each
            compared with plain quarter-pel copy.
"""
import json, math, os, subprocess, sys, tempfile
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rd import bd_rate
from bounds_study import x264_point, CRFS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREDS = ["zero", "int", "qpel", "global", "bg", "all"]
QS = [3, 5, 8, 12, 18, 27, 40]
STEPS = [("int", "zero"), ("qpel", "int"), ("global", "qpel"), ("bg", "qpel"), ("all", "qpel")]
SERIES = ["qpel", "avg", "extrap", "dct3d", "series", "back", "lsq", "oracle", "oracle_ms"]


def psnr(mse):
    return 10 * math.log10(255 ** 2 / mse)


def clip_job(args):
    clip, PREDS = args
    name = os.path.splitext(os.path.basename(clip))[0]
    with tempfile.TemporaryDirectory() as tmp:
        x264 = {pr: [x264_point(clip, pr, c, tmp) for c in CRFS] for pr in ("veryfast", "medium")}
    exe = os.path.join(ROOT, "target", "release", "ladder")
    out = subprocess.run([exe, clip, ",".join(PREDS), ",".join(map(str, QS))],
                         check=True, capture_output=True, text=True).stdout
    runs = [json.loads(l) for l in out.splitlines()]
    curves, gauss, modes = {}, {}, {}
    for r in runs:
        kb = lambda bits: bits * 30 / 1000
        p = psnr(r["mse"][0])
        curves.setdefault(r["pred"], []).append((kb(r["coef_bits"] + r["side_bits"]), p))
        gauss.setdefault(r["pred"], []).append((kb(r["gauss_bits"] + r["side_bits"]), p))
        if r["q"] == 12:
            modes[r["pred"]] = {k: v for k, v in r.items() if isinstance(v, int) and k != "q"}
    xv = [(k, p) for _, p, k in x264["veryfast"]]
    xm = [(k, p) for _, p, k in x264["medium"]]
    return name, xv, xm, curves, gauss, modes


def fmt(v):
    return "n/a" if v != v else f"{v:+.0f}%"


def main():
    global PREDS
    clips = sys.argv[1:]
    series = clips and clips[0] == "--series"
    if series:
        clips, PREDS = clips[1:], SERIES
    subprocess.run(["cargo", "build", "--release", "-q", "-p", "sprung-bench", "--bin", "ladder"],
                   cwd=ROOT, check=True)
    with Pool(4) as pool:
        results = pool.map(clip_job, [(c, PREDS) for c in clips])
    if series:
        return report_series(results)
    print("### Models vs x264 veryfast (BD-rate on PSNR-Y, P-frames)\n")
    print("| clip | x264 medium | " + " | ".join(PREDS) + " | all, Gaussian bound |")
    print("|---|---:|" + "---:|" * (len(PREDS) + 1))
    for name, xv, xm, curves, gauss, _ in results:
        cells = [fmt(bd_rate(xv, curves[p])) for p in PREDS]
        print(f"| {name} | {fmt(bd_rate(xv, xm))} | " + " | ".join(cells) + f" | {fmt(bd_rate(xv, gauss['all']))} |")
    print("\n### Value of each tool (BD-rate of the richer model vs the poorer one)\n")
    print("| clip | " + " | ".join(f"{a} vs {b}" for a, b in STEPS) + " | blocks using mv / global / bg in `all` (q=12) |")
    print("|---|" + "---:|" * len(STEPS) + "---|")
    for name, _, _, curves, _, modes in results:
        cells = [fmt(bd_rate(curves[b], curves[a])) for a, b in STEPS]
        mv, gl, bg = (modes["all"][k] for k in ("mv", "global", "bg"))
        tot = mv + gl + bg
        print(f"| {name} | " + " | ".join(cells) +
              f" | {100 * mv / tot:.0f}% / {100 * gl / tot:.0f}% / {100 * bg / tot:.0f}% |")


def report_series(results):
    others = PREDS[1:]
    print("### Series predictors vs plain quarter-pel copy (BD-rate on PSNR-Y, total bits)\n")
    print("| clip | qpel vs x264 veryfast | " + " | ".join(others) + " |")
    print("|---|---:|" + "---:|" * len(others))
    for name, xv, _, curves, _, _ in results:
        cells = [fmt(bd_rate(curves["qpel"], curves[p])) for p in others]
        print(f"| {name} | {fmt(bd_rate(xv, curves['qpel']))} | " + " | ".join(cells) + " |")
    print("\n### Share of macroblocks using a series mode (q=12)\n")
    print("| clip | " + " | ".join(others) + " |")
    print("|---|" + "---:|" * len(others))
    for name, _, _, _, _, modes in results:
        cells = []
        for p in others:
            m = modes[p]
            tot = sum(m.values())
            cells.append(f"{100 * (tot - m['mv']) / tot:.0f}%")
        print(f"| {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
