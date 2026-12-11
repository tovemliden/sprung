#!/usr/bin/env python3
"""Receiver-side strategies, measured with x264 as a neutral proxy codec.

For each clip, compares against full resolution / full frame rate:
  res75, res50   encode at 75% / 50% size (lanczos), receiver upscales (lanczos)
  fps50_dup      encode every other frame, receiver repeats frames
  fps50_mci      encode every other frame, receiver motion-interpolates (ffmpeg minterpolate)
Reports BD-rate on PSNR-Y and on SSIM-Y (as dB: -10 log10(1 - ssim)), plus
encoder time relative to full. Single-threaded x264 veryfast, zerolatency.

All clips must be labelled 30 fps (frame-exact comparison assumes it).
Usage: scripts/strategy_study.py clip.y4m ...
"""
import math, os, re, subprocess, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rd import bd_rate

CRFS = [20, 26, 32, 38]
VARIANTS = ["full", "res75", "res50", "fps50_dup", "fps50_mci"]


def sh(cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True)


def probe(clip):
    out = sh(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
              "stream=width,height,nb_read_frames", "-of", "csv=p=0", clip]).stdout.strip().split(",")
    return int(out[0]), int(out[1]), int(out[2])


def even(x):
    return max(2, int(round(x / 2)) * 2)


def point(clip, variant, crf, w, h, n, tmp):
    enc = os.path.join(tmp, "e.mkv")
    vf, rate = [], "30"
    if variant.startswith("res"):
        s = int(variant[3:]) / 100
        vf = ["-vf", f"scale={even(w * s)}:{even(h * s)}:flags=lanczos"]
    if variant.startswith("fps50"):
        vf, rate = ["-vf", "select=not(mod(n\\,2)),setpts=N/15/TB", "-r", "15"], "15"
    x264 = ["-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency", "-crf", str(crf),
            "-threads", "1"]
    # Pre-filter to raw first so encode time measures the encoder only.
    pre = os.path.join(tmp, "pre.y4m")
    sh(["ffmpeg", "-y", "-i", clip, *vf, "-pix_fmt", "yuv420p", pre] if vf else
       ["ffmpeg", "-y", "-i", clip, "-pix_fmt", "yuv420p", pre])
    t0 = time.perf_counter()
    sh(["ffmpeg", "-y", "-threads", "1", "-i", pre, *x264, "-an", enc])
    t_enc = time.perf_counter() - t0
    sizes = sh(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=size",
                "-of", "csv=p=0", enc]).stdout.split()
    kbps = sum(map(int, sizes)) * 8 / (n / 30) / 1000
    # Receiver side: decode to raw at the coded size/rate, then restore w x h @ 30 fps.
    dec = os.path.join(tmp, "d.yuv")
    if variant.startswith("res"):
        sh(["ffmpeg", "-y", "-i", enc, "-vf", f"scale={w}:{h}:flags=lanczos", "-f", "rawvideo",
            "-pix_fmt", "yuv420p", dec])
    elif variant.startswith("fps50"):
        half = os.path.join(tmp, "h.yuv")
        sh(["ffmpeg", "-y", "-i", enc, "-f", "rawvideo", "-pix_fmt", "yuv420p", half])
        fs = w * h * 3 // 2
        data = open(half, "rb").read()
        frames = [data[i:i + fs] for i in range(0, len(data), fs)]
        if variant == "fps50_dup":
            open(dec, "wb").write(b"".join(f for f in frames for _ in (0, 1)))
        else:
            raw15 = ["-f", "rawvideo", "-s", f"{w}x{h}", "-pix_fmt", "yuv420p", "-framerate", "15"]
            sh(["ffmpeg", "-y", *raw15, "-i", half, "-vf",
                "minterpolate=fps=30:mi_mode=mci:mc_mode=aobmc:me_mode=bidir",
                "-f", "rawvideo", "-pix_fmt", "yuv420p", dec])
    else:
        sh(["ffmpeg", "-y", "-i", enc, "-f", "rawvideo", "-pix_fmt", "yuv420p", dec])
    src = os.path.join(tmp, "s.yuv")
    if not os.path.exists(src):
        sh(["ffmpeg", "-y", "-i", clip, "-f", "rawvideo", "-pix_fmt", "yuv420p", src])
    m = min(n, os.path.getsize(dec) // (w * h * 3 // 2))  # interpolation may drop the tail
    raw = ["-f", "rawvideo", "-s", f"{w}x{h}", "-pix_fmt", "yuv420p"]
    log = subprocess.run(["ffmpeg", *raw, "-i", dec, *raw, "-i", src, "-frames:v", str(m), "-lavfi",
                          "[0:v]split[a][b];[1:v]split[c][d];[a][c]psnr;[b][d]ssim", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    psnr = float(re.findall(r"PSNR y:([0-9.]+)", log)[-1])
    ssim = float(re.findall(r"SSIM Y:([0-9.]+)", log)[-1])
    return kbps, psnr, -10 * math.log10(max(1e-10, 1 - ssim)), t_enc


def main():
    clips = sys.argv[1:]
    print("| clip | variant | kbit/s @ PSNR-Y (CRF 20..38) | BD-rate PSNR | BD-rate SSIM | encoder time |")
    print("|---|---|---|---:|---:|---:|")
    for clip in clips:
        w, h, n = probe(clip)
        name = os.path.splitext(os.path.basename(clip))[0]
        res = {}
        with tempfile.TemporaryDirectory() as tmp:
            for v in VARIANTS:
                res[v] = [point(clip, v, c, w, h, n, tmp) for c in CRFS]
                pts = res[v]
                base = res["full"]
                bd_p = bd_rate([(k, p) for k, p, _, _ in base], [(k, p) for k, p, _, _ in pts])
                bd_s = bd_rate([(k, s) for k, _, s, _ in base], [(k, s) for k, _, s, _ in pts])
                t = sum(x[3] for x in pts) / sum(x[3] for x in base)
                rd = ", ".join(f"{k:.0f}@{p:.1f}" for k, p, _, _ in pts)
                print(f"| {name} | {v} | {rd} | {bd_p:+.1f}% | {bd_s:+.1f}% | {t:.2f}x |", flush=True)


if __name__ == "__main__":
    main()
