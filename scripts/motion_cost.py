#!/usr/bin/env python3
"""Cheaper motion: bits vs encoder work for each search option (docs/motion-cost.md).

Options (ladder suffixes): full ±16 search (baseline), `@fast` (predicted
candidates + small diamond), `@fastp` (fast + sub-pel from a parabola through
integer SADs, no interpolation search), `@rx` / `@rxr` (receiver estimates
motion from decoded frames and returns it; camera does no search, `rxr` adds
the sub-pel refinement), and `zero` (no motion).

Usage: [GAP_CACHE=dir] scripts/motion_cost.py [--frames N] clip.y4m ...
       scripts/motion_cost.py --report out.json
"""
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(__file__))
import gap_study  # noqa: E402
from gap_study import safe_bd  # noqa: E402

PREDS = ["mvp:none", "mvp:none@fast", "mvp:none@fastp", "mvp:none@rx", "mvp:none@rxr", "zero"]
OPS = gap_study.OPS


def ops_mb(g):
    return g["me_pos_mb"] * OPS["me"] + g["pred_mb"] * OPS["pred"] + g["xform_mb"] * OPS["xform"]


def analyse(clip, rows):
    honest = lambda r: r["gap"]["adaptive"]["comp"] + r["side_bits"]
    wp = lambda r: 10 * math.log10(255**2 / r["gap"]["wmse"])
    by = {p: [r for r in rows if r["pred"] == p] for p in PREDS}
    base = [(honest(r), wp(r)) for r in by[PREDS[0]]]
    out = {"clip": os.path.basename(clip).removesuffix(".y4m")}
    # Near-static clips: quality barely moves with the step, so the BD fit is
    # meaningless (all options code them alike).
    out["static"] = max(q for _, q in base) - min(q for _, q in base) < 1.0
    for p in PREDS:
        rs = by[p]
        out[p] = {
            "bd": safe_bd(base, [(honest(r), wp(r)) for r in rs]),
            "ops_mb": sum(ops_mb(r["gap"]) for r in rs) / len(rs),
            "rx_mb": sum(r["gap"]["rx_pos_mb"] for r in rs) / len(rs) * OPS["me"],
        }
    return out


def report(res):
    names = {"mvp:none": "full ±16", "mvp:none@fast": "fast", "mvp:none@fastp": "fast + parabola",
             "mvp:none@rx": "receiver, no refine", "mvp:none@rxr": "receiver + sub-pel", "zero": "no motion"}
    print("| clip | " + " | ".join(names[p] for p in PREDS[1:]) + " |")
    print("|---|" + "---:|" * (len(PREDS) - 1))
    for r in res:
        if r["static"]:
            print(f"| {r['clip']} | " + " | ".join("static" for _ in PREDS[1:]) + " |")
            continue
        print(f"| {r['clip']} | " + " | ".join(f"{r[p]['bd']:+.0f}%" for p in PREDS[1:]) + " |")
    res = [r for r in res if not r["static"]]
    med = lambda xs: sorted(xs)[len(xs) // 2]
    ok = lambda p: [r[p]["bd"] for r in res if r[p]["bd"] == r[p]["bd"]]
    print("| **median** | " + " | ".join(f"**{med(ok(p)):+.0f}%**" for p in PREDS[1:]) + " |")
    print("| worst | " + " | ".join(f"{max(ok(p)):+.0f}%" for p in PREDS[1:]) + " |")
    print("\n| option | camera ops per macroblock | vs full search | receiver ops per macroblock |\n|---|---:|---:|---:|")
    full = med([r[PREDS[0]]["ops_mb"] for r in res])
    for p in PREDS:
        o = med([r[p]["ops_mb"] for r in res])
        rx = med([r[p]["rx_mb"] for r in res])
        print(f"| {names[p]} | {o/1000:.1f} k | {full/o:.0f}× less | {rx/1000:.0f} k |")


def main():
    args = sys.argv[1:]
    if args[0] == "--report":
        return report(json.load(open(args[1])))
    frames, cache = 30, os.environ.get("GAP_CACHE")
    if args[0] == "--frames":
        frames, args = int(args[1]), args[2:]
    if cache:
        os.makedirs(cache, exist_ok=True)
    gap_study.PREDS = PREDS
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        res = list(ex.map(lambda c: analyse(c, gap_study.run(c, frames, cache)), args))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
