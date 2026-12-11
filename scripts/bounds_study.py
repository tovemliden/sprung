#!/usr/bin/env python3
"""How far is a real encoder from model-based rate bounds?

For each clip and each x264 encode (veryfast / medium, -tune psnr, zerolatency,
single thread, CRF sweep), take x264's per-plane MSE on P-frames (frames 1..)
and its P-frame bits, then ask `bounds` (sprung-bench) for the rate of the
same per-plane distortion under several models:

  pred  = zero (previous frame as is) | int16 (integer motion, +-16, 16x16)
  model = 1 class (stationary) | 8 classes (per-macroblock energy class)

Reported per P-frame in kbit/s at 30 fps:
  lower  = Shannon lower bound (Laplacian entropy powers) + side info
  upper  = min(Gaussian water-filling, ideal ECSQ) + side info
  (the R(D) of the independent-component model lies between them)

Usage: scripts/bounds_study.py clip.y4m ...
"""
import json, os, re, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CRFS = [18, 23, 28, 33, 38]
PRESETS = ["veryfast", "medium"]
MODELS = [("zero", 8), ("int16", 1), ("int16", 8)]


def sh(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def x264_point(clip, preset, crf, tmp):
    enc = os.path.join(tmp, "e.mkv")
    sh(["ffmpeg", "-y", "-threads", "1", "-i", clip, "-c:v", "libx264", "-preset", preset,
        "-tune", "psnr,zerolatency", "-x264-params", "scenecut=0:keyint=1000", "-crf", str(crf),
        "-threads", "1", "-an", enc])
    pk = sh(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=size,flags",
             "-of", "csv=p=0", enc]).stdout.split()
    sizes = [int(x.split(",")[0]) for x in pk]
    keys = [i for i, x in enumerate(pk) if "K" in x.split(",")[1]]
    assert keys == [0], f"expected one keyframe, got {keys}"
    w, h = sh(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
               "-of", "csv=p=0", clip]).stdout.strip().split(",")
    dec, src, stats = (os.path.join(tmp, n) for n in ("d.yuv", "s.yuv", "ps.txt"))
    sh(["ffmpeg", "-y", "-i", enc, "-f", "rawvideo", "-pix_fmt", "yuv420p", dec])
    sh(["ffmpeg", "-y", "-i", clip, "-f", "rawvideo", "-pix_fmt", "yuv420p", src])
    raw = ["-f", "rawvideo", "-s", f"{w}x{h}", "-pix_fmt", "yuv420p"]
    subprocess.run(["ffmpeg", *raw, "-i", dec, *raw, "-i", src, "-lavfi", f"psnr=stats_file={stats}",
                    "-f", "null", "-"], capture_output=True)
    rows = [dict(kv.split(":") for kv in line.split()) for line in open(stats)]
    p = rows[1:]  # P-frames only
    mse = [sum(float(r[k]) for r in p) / len(p) for k in ("mse_y", "mse_u", "mse_v")]
    psnr_y = 10 * __import__("math").log10(255 ** 2 / mse[0])
    kbps = sum(sizes[1:]) * 8 / len(p) * 30 / 1000
    return mse, psnr_y, kbps


def main():
    sh(["cargo", "build", "--release", "-q", "-p", "sprung-bench", "--bin", "bounds"], cwd=ROOT)
    exe = os.path.join(ROOT, "target", "release", "bounds")
    hdr = " | ".join(f"{p}/{c}cl lower..upper" for p, c in MODELS)
    print(f"| clip | x264 | PSNR-Y (P) | x264 kbit/s | {hdr} |")
    print("|---|---|---:|---:|" + "---:|" * len(MODELS))
    for clip in sys.argv[1:]:
        name = os.path.splitext(os.path.basename(clip))[0]
        with tempfile.TemporaryDirectory() as tmp:
            pts = [(pr, crf, *x264_point(clip, pr, crf, tmp)) for pr in PRESETS for crf in CRFS]
        targets = [",".join(f"{d:.4f}" for d in mse) for *_, mse, _, _ in pts]
        res = {}
        for pred, cl in MODELS:
            out = sh([exe, clip, pred, str(cl), *targets]).stdout.splitlines()
            res[(pred, cl)] = [json.loads(l) for l in out]
        for i, (pr, crf, mse, psnr_y, kbps) in enumerate(pts):
            cells = []
            for m in MODELS:
                r = res[m][i]
                k = lambda bits: (bits + r["side"]) * 30 / 1000
                cells.append(f"{k(r['slb']):.0f}..{k(min(r['gauss'], r['ecsq'])):.0f}")
            print(f"| {name} | {pr} crf{crf} | {psnr_y:.2f} | {kbps:.0f} | " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    main()
