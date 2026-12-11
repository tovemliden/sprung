#!/usr/bin/env python3
"""Intra-only rate-distortion comparison: sprung vs x264 (all-intra, keyint=1).

Usage: scripts/compare_intra.py [--frames N] clip.y4m ...
Builds sprung in release mode, encodes each clip at QPs 22/27/32/37 with
sprung and with x264 (single thread, -tune psnr), and reports BD-rate of
sprung relative to each x264 preset (negative = sprung needs fewer bits).
Pure standard library; needs ffmpeg/ffprobe with libx264.
"""
import argparse, os, re, subprocess, sys, tempfile, time

QPS = [22, 27, 32, 37]
X264_PRESETS = ["ultrafast", "veryfast", "medium"]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def y4m_size(path):
    out = run(["ffprobe", "-v", "error", "-select_streams", "v:0",
               "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", path]).stdout
    return out.strip()


def x264_point(clip, preset, qp, frames, tmp):
    out = os.path.join(tmp, "x.mkv")
    t0 = time.perf_counter()
    run(["ffmpeg", "-y", "-threads", "1", "-i", clip, "-frames:v", str(frames),
         "-c:v", "libx264", "-preset", preset, "-tune", "psnr", "-qp", str(qp),
         "-g", "1", "-threads", "1", "-an", out])
    dt = time.perf_counter() - t0
    sizes = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                 "packet=size", "-of", "csv=p=0", out]).stdout.split()
    n = len(sizes)
    kbps = sum(map(int, sizes)) * 8 * 30 / n / 1000
    # PSNR on raw frames, index-aligned.
    size = y4m_size(clip)
    src, dec = os.path.join(tmp, "s.yuv"), os.path.join(tmp, "d.yuv")
    run(["ffmpeg", "-y", "-i", clip, "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "yuv420p", src])
    run(["ffmpeg", "-y", "-i", out, "-f", "rawvideo", "-pix_fmt", "yuv420p", dec])
    raw = ["-f", "rawvideo", "-s", size, "-pix_fmt", "yuv420p"]
    log = subprocess.run(["ffmpeg", *raw, "-i", dec, *raw, "-i", src, "-lavfi", "psnr", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    psnr = float(re.findall(r" y:([0-9.]+)", log)[-1])
    return kbps, psnr, n / dt


def sprung_points(clip, frames):
    exe = os.path.join(ROOT, "target", "release", "sprung")
    out = run([exe, "eval", clip, "--frames", str(frames), "--qp", ",".join(map(str, QPS))]).stdout
    pts = []
    for line in out.splitlines()[2:]:
        c = [x.strip() for x in line.strip("|").split("|")]
        pts.append((float(c[2]), float(c[3]), float(c[5])))
    return pts


def solve(a, b):
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(m[r][i]))
        m[i], m[p] = m[p], m[i]
        for r in range(n):
            if r != i:
                f = m[r][i] / m[i][i]
                m[r] = [x - f * y for x, y in zip(m[r], m[i])]
    return [m[i][n] / m[i][i] for i in range(n)]


def polyfit3(x, y):
    a = [[sum(xi ** (i + j) for xi in x) for j in range(4)] for i in range(4)]
    b = [sum(yi * xi ** i for xi, yi in zip(x, y)) for i in range(4)]
    return solve(a, b)


def integral(c, lo, hi):
    F = lambda t: sum(ci * t ** (i + 1) / (i + 1) for i, ci in enumerate(c))
    return F(hi) - F(lo)


def bd_rate(ref, test):
    """Bjøntegaard delta rate (%): average bitrate change of `test` vs `ref` at equal PSNR."""
    import math
    rp, rr = [p for _, p, *_ in ref], [math.log10(r) for r, *_ in ref]
    tp, tr = [p for _, p, *_ in test], [math.log10(r) for r, *_ in test]
    lo, hi = max(min(rp), min(tp)), min(max(rp), max(tp))
    if lo >= hi:
        return float("nan")
    cr, ct = polyfit3(rp, rr), polyfit3(tp, tr)
    avg = (integral(ct, lo, hi) - integral(cr, lo, hi)) / (hi - lo)
    return (10 ** avg - 1) * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("clips", nargs="+")
    a = ap.parse_args()
    run(["cargo", "build", "--release", "-q", "-p", "sprung"], cwd=ROOT)
    print("| clip | encoder | QP 22..37: kbit/s @ PSNR-Y | mean fps | BD-rate of sprung vs this |")
    print("|---|---|---|---:|---:|")
    with tempfile.TemporaryDirectory() as tmp:
        for clip in a.clips:
            name = os.path.splitext(os.path.basename(clip))[0]
            sp = sprung_points(clip, a.frames)
            fmt = lambda pts: ", ".join(f"{r:.0f}@{p:.1f}" for r, p, _ in pts)
            print(f"| {name} | sprung | {fmt(sp)} | {sum(f for *_, f in sp) / len(sp):.0f} | |")
            for preset in X264_PRESETS:
                xp = [x264_point(clip, preset, qp, a.frames, tmp) for qp in QPS]
                print(f"| {name} | x264 {preset} | {fmt(xp)} | {sum(f for *_, f in xp) / len(xp):.0f} "
                      f"| {bd_rate(xp, sp):+.1f}% |")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
