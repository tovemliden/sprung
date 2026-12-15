#!/usr/bin/env python3
"""Per-part gap analysis of the model codec (docs/gap.md).

Runs `ladder` with the practical predictor (`mvp:none`) and the prediction
ceiling (`oracle_ms`) on every clip, and reports, as a share of the honest
bitrate (adaptive probabilities, side information included):

* learning cost: adaptive minus free (static) probabilities
* context gain: best richer context model vs the current one
* quantizer gap: static scalar-quantizer bits above the memoryless Shannon
  lower bound at the same per-coefficient distortion (upper bound on gain)
* prediction gap: BD-rate of the ceiling predictor vs the practical one
* side information and colour split, and estimated operations per frame

Quality is the objective's colour-weighted PSNR (docs/objective.md).

Usage: [GAP_CACHE=dir] scripts/gap_study.py [--frames N] clip.y4m ...
(GAP_CACHE keeps each clip's raw ladder output, so re-analysis is instant.)
"""
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(__file__))
from rd import bd_rate  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LADDER = os.path.join(ROOT, "target/release/ladder")
QS = [9, 16, 27, 40]
PREDS = ["mvp:none", "oracle_ms"]
# Estimated scalar operations (see docs/gap.md): per integer search position
# (16x16 SAD), per sub-pel candidate (bilinear interpolation + SAD), per 8x8
# transform (fast DCT), per coded symbol (binarize + adaptive bins).
OPS = {"me": 256 * 2, "pred": 256 * 10, "xform": 2 * 8 * 30, "sym": 12}


def run(clip, frames, cache):
    path = os.path.join(cache, f"{os.path.basename(clip)}.{frames}.jsonl") if cache else None
    if path and os.path.exists(path):
        return [json.loads(l) for l in open(path)]
    out = subprocess.run([LADDER, clip, ",".join(PREDS), ",".join(map(str, QS)), str(frames)],
                         capture_output=True, text=True, check=True).stdout
    if path:
        with open(path, "w") as f:
            f.write(out)
    return [json.loads(l) for l in out.splitlines() if l.startswith("{")]


def safe_bd(a, b):
    try:
        return bd_rate(a, b)
    except (OverflowError, ValueError, ZeroDivisionError):
        return float("nan")


def wpsnr(r):
    return 10 * math.log10(255**2 / r["gap"]["wmse"])


def analyse(clip, rows):
    by = {p: [r for r in rows if r["pred"] == p] for p in PREDS}
    honest = lambda r: r["gap"]["adaptive"]["comp"] + r["side_bits"]
    pts = {p: [(honest(r), wpsnr(r)) for r in by[p]] for p in PREDS}
    res = {"clip": os.path.basename(clip).removesuffix(".y4m"), "pred_gap": safe_bd(pts["mvp:none"], pts["oracle_ms"])}
    shares = []
    for r in by["mvp:none"]:
        g, h = r["gap"], honest(r)
        a = g["adaptive"]
        best = min(a, key=a.get)
        ops = {"me": g["me_pos_mb"] * OPS["me"], "pred": g["pred_mb"] * OPS["pred"],
               "xform": g["xform_mb"] * OPS["xform"]}
        mbs = r["mbs"] if "mbs" in r else None
        shares.append({
            "q": r["q"], "kbit": h / 1000, "wpsnr": wpsnr(r),
            "learn": (a["comp"] - r["coef_bits"]) / h * 100,
            "ctx": (a["comp"] - a[best]) / h * 100, "ctx_best": best,
            "quant": (r["coef_bits"] - g["slb"]) / h * 100,
            "side": r["side_bits"] / h * 100,
            "c_in": g["split"][1] / h * 100, "c_out": g["split"][2] / h * 100,
            "c_out_px": g["c_out_frac"] * 100,
            "ops_mb": ops, "sym": g["symbols"],
        })
    res["q"] = shares
    return res


def report(results):
    """Markdown: per clip, shares averaged over the quantizer steps."""
    cols = ["learn", "ctx", "quant", "side", "c_in", "c_out", "c_out_px"]
    print("| clip | kbit/frame (q9–q40) | prediction gap | learning cost | context gain | quantizer gap ≤ | side info | colour bits in / out of range | pixels out of range | motion search share of ops |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    groups = {}
    for r in results:
        m = {c: sum(x[c] for x in r["q"]) / len(r["q"]) for c in cols}
        ops = [x["ops_mb"] for x in r["q"]]
        me = sum(o["me"] / (o["me"] + o["pred"] + o["xform"]) for o in ops) / len(ops) * 100
        kb = f"{r['q'][0]['kbit']:.0f}–{r['q'][-1]['kbit']:.1f}"
        print(f"| {r['clip']} | {kb} | {r['pred_gap']:+.0f}% | {m['learn']:+.1f}% | {m['ctx']:.1f}% | {m['quant']:.0f}% | {m['side']:.0f}% | {m['c_in']:.0f}% / {m['c_out']:.1f}% | {m['c_out_px']:.0f}% | {me:.0f}% |")
        g = "roi" if "roi" in r["clip"] else "all"
        groups.setdefault("all", []).append((r, m, me))
    for g, rows in groups.items():
        med = lambda xs: sorted(xs)[len(xs) // 2]
        pg = [r["pred_gap"] for r, _, _ in rows if r["pred_gap"] == r["pred_gap"]]
        print(f"| **median ({len(rows)} clips)** | | {med(pg):+.0f}% | {med([m['learn'] for _, m, _ in rows]):+.1f}% | {med([m['ctx'] for _, m, _ in rows]):.1f}% | {med([m['quant'] for _, m, _ in rows]):.0f}% | {med([m['side'] for _, m, _ in rows]):.0f}% | {med([m['c_in'] for _, m, _ in rows]):.0f}% / {med([m['c_out'] for _, m, _ in rows]):.1f}% | {med([m['c_out_px'] for _, m, _ in rows]):.0f}% | {med([me for _, _, me in rows]):.0f}% |")
    best = {}
    for r in results:
        for x in r["q"]:
            best[x["ctx_best"]] = best.get(x["ctx_best"], 0) + 1
    print(f"\nBest context model (count over clips × steps): {best}")
    by_q = {}
    for r in results:
        for x in r["q"]:
            by_q.setdefault(x["q"], []).append(x)
    print("\n| step | learning cost | context gain | quantizer gap ≤ | side info |\n|---|---:|---:|---:|---:|")
    for q, xs in sorted(by_q.items()):
        med = lambda k: sorted(x[k] for x in xs)[len(xs) // 2]
        print(f"| q{q:g} | {med('learn'):+.1f}% | {med('ctx'):.1f}% | {med('quant'):.0f}% | {med('side'):.0f}% |")


def main():
    args = sys.argv[1:]
    if args[0] == "--report":
        return report(json.load(open(args[1])))
    frames, cache = 30, os.environ.get("GAP_CACHE")
    if args[0] == "--frames":
        frames, args = int(args[1]), args[2:]
    if cache:
        os.makedirs(cache, exist_ok=True)
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        results = list(ex.map(lambda c: analyse(c, run(c, frames, cache)), args))
    print(json.dumps(results))


if __name__ == "__main__":
    main()
