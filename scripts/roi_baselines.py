#!/usr/bin/env python3
"""Fixed-camera ROI proxies: JPEG per frame, tiled JPEG with a receiver-side
tile cache (only tiles that changed are sent), (libjpeg-turbo via Pillow, as an
on-camera software baseline) vs x264 (zerolatency) vs the closed-loop model
codec. BD-rate on PSNR-Y vs JPEG; rates in kbit/s at the clip's frame rate.
Predictive codecs are measured on P-frames only (with acknowledgement-based
references, keyframes are rare on a long stream).

Usage: scripts/roi_baselines.py clip.y4m ...
"""
import io, json, math, os, subprocess, sys, tempfile, time
from multiprocessing import Pool

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rd import bd_rate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JPEG_Q = [20, 35, 50, 65, 80, 90]
CRFS = [20, 25, 30, 35, 40]
LADDER = ["mvp:none", "bg", "mvp:none@aif"]
LADDER_Q = [5, 9, 16, 27, 40]


def read_y4m(path):
    with open(path, "rb") as f:
        hdr = f.readline().decode().split()
        w = int(next(t for t in hdr if t[0] == "W")[1:])
        h = int(next(t for t in hdr if t[0] == "H")[1:])
        fps = next(t for t in hdr if t[0] == "F")[1:].split(":")
        fps = int(fps[0]) / int(fps[1])
        frames = []
        n = w * h * 3 // 2
        while f.readline():
            b = f.read(n)
            if len(b) < n:
                break
            y = np.frombuffer(b[: w * h], np.uint8).reshape(h, w)
            u = np.frombuffer(b[w * h : w * h * 5 // 4], np.uint8).reshape(h // 2, w // 2)
            v = np.frombuffer(b[w * h * 5 // 4 :], np.uint8).reshape(h // 2, w // 2)
            frames.append((y, u, v))
    return w, h, fps, frames


def psnr(mse):
    return 10 * math.log10(255**2 / max(mse, 1e-9))


def jpeg_curve(frames):
    pts, enc_ms = [], []
    for q in JPEG_Q:
        bits, mse = 0, 0.0
        for y, u, v in frames:
            ycc = np.dstack([y, u.repeat(2, 0).repeat(2, 1), v.repeat(2, 0).repeat(2, 1)])
            im = Image.fromarray(ycc, "YCbCr")
            buf = io.BytesIO()
            t = time.perf_counter()
            im.save(buf, "JPEG", quality=q, subsampling=2)
            enc_ms.append((time.perf_counter() - t) * 1000)
            bits += buf.tell() * 8
            dec = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("YCbCr"))[:, :, 0].astype(np.float64)
            mse += ((dec - y) ** 2).mean()
        pts.append((q, bits / len(frames), psnr(mse / len(frames))))
    return pts, sum(enc_ms) / len(enc_ms)


TILE = 64
TILE_T = [0.5, 1, 2, 3, 5]


def jpeg_payload(b):
    """Bytes after the SOS header (entropy-coded data + EOI): the cost of a
    tile when tables and headers are shared once per stream."""
    i = b.find(b"\xff\xda")
    seg = (b[i + 2] << 8) | b[i + 3]
    return len(b) - (i + 2 + seg)


def jpeg_tiles_points(frames):
    """Tiled JPEG: frame 0 sends every tile; afterwards a 64x64 tile is
    re-encoded (quality q) only when its mean absolute luma difference to the
    receiver's cached tile exceeds T. Returns (q, T, bits/frame full,
    bits/frame payload+2 bytes index, PSNR-Y of what the receiver shows,
    share of tiles sent), P-frames only."""
    pts = []
    h, w = frames[0][0].shape
    for q in JPEG_Q:
        for T in TILE_T:
            cy = np.zeros((h, w)); cu = np.zeros((h // 2, w // 2)); cv = np.zeros((h // 2, w // 2))
            full = pay = 0
            mse = 0.0
            sent = tot = 0
            for t, (y, u, v) in enumerate(frames):
                for ty in range(0, h, TILE):
                    for tx in range(0, w, TILE):
                        sy, sx = slice(ty, ty + TILE), slice(tx, tx + TILE)
                        cs = (slice(ty // 2, (ty + TILE) // 2), slice(tx // 2, (tx + TILE) // 2))
                        if t > 0:
                            tot += 1
                            if np.abs(y[sy, sx] - cy[sy, sx]).mean() <= T:
                                continue
                            sent += 1
                        uu, vv = u[cs], v[cs]
                        ycc = np.dstack([y[sy, sx], uu.repeat(2, 0).repeat(2, 1), vv.repeat(2, 0).repeat(2, 1)]).astype(np.uint8)
                        buf = io.BytesIO()
                        Image.fromarray(ycc, "YCbCr").save(buf, "JPEG", quality=q, subsampling=2)
                        b = buf.getvalue()
                        if t > 0:
                            full += len(b) * 8
                            pay += (jpeg_payload(b) + 2) * 8
                        dec = np.asarray(Image.open(io.BytesIO(b)).convert("YCbCr")).astype(np.float64)
                        cy[sy, sx] = dec[:, :, 0]
                        cu[cs] = dec[::2, ::2, 1]
                        cv[cs] = dec[::2, ::2, 2]
                if t > 0:
                    mse += ((cy - y) ** 2).mean()
            n = len(frames) - 1
            pts.append((q, T, full / n, pay / n, psnr(mse / n), sent / tot))
    return pts


def pareto(pts):
    """Points (rate, psnr) not beaten on both, sorted by rate."""
    pts = sorted(pts)
    out, best = [], -1e9
    for r, p in pts:
        if p > best:
            out.append((r, p))
            best = p
    return out


def x264_curve(clip, preset, w, h, tmp):
    pts = []
    for crf in CRFS:
        enc = os.path.join(tmp, "e.mkv")
        t = time.perf_counter()
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-threads", "1", "-i", clip, "-c:v", "libx264", "-preset", preset,
                        "-tune", "psnr,zerolatency", "-x264-params", "scenecut=0:keyint=100000", "-crf", str(crf),
                        "-threads", "1", "-an", enc], check=True)
        secs = time.perf_counter() - t
        pk = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=size",
                             "-of", "csv=p=0", enc], check=True, capture_output=True, text=True).stdout.split()
        sizes = [int(s) for s in pk]
        dec = os.path.join(tmp, "d.yuv")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", enc, "-f", "rawvideo", "-pix_fmt", "yuv420p", dec], check=True)
        d = np.fromfile(dec, np.uint8).reshape(-1, w * h * 3 // 2)[:, : w * h].astype(np.float64)
        pts.append((crf, d, sizes, secs))
    return pts


def clip_job(clip):
    name = os.path.splitext(os.path.basename(clip))[0]
    w, h, fps, frames = read_y4m(clip)
    jpeg, jpeg_ms = jpeg_curve(frames)
    y8 = [(y.astype(np.float64), u.astype(np.float64), v.astype(np.float64)) for y, u, v in frames]
    tiles = jpeg_tiles_points(y8)
    src = np.stack([f[0] for f in frames]).reshape(len(frames), -1).astype(np.float64)
    x264 = {}
    with tempfile.TemporaryDirectory() as tmp:
        for preset in ("ultrafast", "veryfast"):
            pts = []
            for crf, d, sizes, secs in x264_curve(clip, preset, w, h, tmp):
                mse = ((d[1:] - src[1:]) ** 2).mean()
                pts.append((crf, sum(sizes[1:]) * 8 / (len(sizes) - 1), psnr(mse), secs / len(frames) * 1000))
            x264[preset] = pts
    out = subprocess.run([os.path.join(ROOT, "target", "release", "ladder"), clip, ",".join(LADDER),
                          ",".join(map(str, LADDER_Q))], check=True, capture_output=True, text=True).stdout
    lad = {}
    for l in out.splitlines():
        r = json.loads(l)
        lad.setdefault(r["pred"], []).append((r["q"], r["coef_bits"] + r["side_bits"], psnr(r["mse"][0])))
    return name, fps, jpeg, jpeg_ms, x264, lad, tiles


def main():
    subprocess.run(["cargo", "build", "--release", "-q", "-p", "sprung-bench", "--bin", "ladder"], cwd=ROOT, check=True)
    with Pool(3) as pool:
        res = pool.map(clip_job, sys.argv[1:])
    cols = ["tiled JPEG (full tiles)", "tiled JPEG (shared headers)", "x264 ultrafast", "x264 veryfast"] + [f"model `{p}`" for p in LADDER]
    print("### BD-rate vs JPEG (PSNR-Y; negative = fewer bits)\n")
    print("| clip | " + " | ".join(cols) + " |")
    print("|---|" + "---:|" * len(cols))
    for name, fps, jpeg, _, x264, lad, tiles in res:
        j = [(b * fps / 1000, p) for _, b, p in jpeg]
        cells = [bd_rate(j, pareto([(t[k] * fps / 1000, t[4]) for t in tiles])) for k in (2, 3)]
        cells += [bd_rate(j, [(b * fps / 1000, p) for _, b, p, _ in x264[k]]) for k in ("ultrafast", "veryfast")]
        cells += [bd_rate(j, [(b * fps / 1000, p) for _, b, p in lad[k]]) for k in LADDER]
        print(f"| {name} | " + " | ".join(f"{c:+.0f}%" for c in cells) + " |")
    print("\n### Rate points (kbit/s at the clip's frame rate, PSNR-Y dB)\n")
    for name, fps, jpeg, jpeg_ms, x264, lad, tiles in res:
        print(f"**{name}** ({fps:g} fps). JPEG encode {jpeg_ms:.1f} ms/frame (x86, 1 thread); "
              f"x264 ultrafast {x264['ultrafast'][2][3]:.1f}, veryfast {x264['veryfast'][2][3]:.1f} ms/frame incl. ffmpeg I/O.\n")
        print("| JPEG q: kbit/s @ dB | x264 veryfast crf: kbit/s @ dB | model `mvp:none` q: kbit/s @ dB |")
        print("|---|---|---|")
        for i in range(max(len(jpeg), len(CRFS), len(LADDER_Q))):
            a = f"q{jpeg[i][0]}: {jpeg[i][1] * fps / 1000:.0f} @ {jpeg[i][2]:.1f}" if i < len(jpeg) else ""
            xv = x264["veryfast"]
            b = f"crf{xv[i][0]}: {xv[i][1] * fps / 1000:.0f} @ {xv[i][2]:.1f}" if i < len(xv) else ""
            m = lad["mvp:none"]
            c = f"q{m[i][0]}: {m[i][1] * fps / 1000:.0f} @ {m[i][2]:.1f}" if i < len(m) else ""
            print(f"| {a} | {b} | {c} |")
        print()
        front = pareto([(t[3] * fps / 1000, t[4]) for t in tiles])
        print("Tiled JPEG, best trade-offs (shared headers): " + "; ".join(
            f"q{t[0]} T{t[1]}: {t[3] * fps / 1000:.0f} kbit/s @ {t[4]:.1f} dB, {100 * t[5]:.0f}% tiles sent"
            for t in tiles if (t[3] * fps / 1000, t[4]) in front) + "\n")


if __name__ == "__main__":
    main()
