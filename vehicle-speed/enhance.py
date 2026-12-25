#!/usr/bin/env python3
"""Image enhancement for traffic videos.

Usage: enhance.py VIDEO_IN VIDEO_OUT [--profile NAME] [--denoise N] [--clahe N]
                  [--sharpen N] [--gamma G] [--upscale F] [--stabilize]

By default the output keeps the exact frame count, fps and geometry of the
input, so the detection pipeline and an existing calibration file still apply.
--upscale and --stabilize change geometry: after either of them the road
calibration must be redone on the enhanced video.

Profiles:
  backlight  - sunset / glare: lift shadows, local contrast (default)
  night      - strong denoise + brightening
  rain       - denoise + mild contrast, no strong sharpening
  plates     - stronger sharpening for reading licence plates (viewing only)
"""
import argparse
import subprocess
import tempfile
import os
from multiprocessing import Pool

import cv2
import numpy as np

PROFILES = {
    "backlight": dict(denoise=3, clahe=2.0, sharpen=0.6, gamma=0.85),
    "night":     dict(denoise=7, clahe=2.5, sharpen=0.4, gamma=0.7),
    "rain":      dict(denoise=5, clahe=1.5, sharpen=0.3, gamma=1.0),
    "plates":    dict(denoise=3, clahe=2.0, sharpen=1.2, gamma=0.9),
}

ap = argparse.ArgumentParser()
ap.add_argument("video_in")
ap.add_argument("video_out")
ap.add_argument("--profile", default="backlight", choices=PROFILES)
ap.add_argument("--denoise", type=float)
ap.add_argument("--clahe", type=float)
ap.add_argument("--sharpen", type=float)
ap.add_argument("--gamma", type=float)
ap.add_argument("--upscale", type=float, default=1.0)
ap.add_argument("--stabilize", action="store_true")
a = ap.parse_args()
cfg = dict(PROFILES[a.profile])
for k in ("denoise", "clahe", "sharpen", "gamma"):
    if getattr(a, k) is not None:
        cfg[k] = getattr(a, k)

lut = np.array([((i / 255.0) ** cfg["gamma"]) * 255 for i in range(256)], np.uint8)
clahe = cv2.createCLAHE(clipLimit=cfg["clahe"], tileGridSize=(8, 8)) if cfg["clahe"] > 0 else None


def enhance(frame):
    d = cfg["denoise"]
    if 0 < d < 5:
        # light noise: bilateral filter, ~2 ms/frame
        frame = cv2.bilateralFilter(frame, 5, d * 7, 5)
    elif d >= 5:
        # heavy noise (night): non-local means with a small search window, ~120 ms/frame
        frame = cv2.fastNlMeansDenoisingColored(frame, None, d, d, 3, 9)
    if a.upscale != 1.0:
        frame = cv2.resize(frame, None, fx=a.upscale, fy=a.upscale, interpolation=cv2.INTER_LANCZOS4)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, aa, bb = cv2.split(lab)
    l = cv2.LUT(l, lut)
    if clahe is not None:
        l = clahe.apply(l)
    frame = cv2.cvtColor(cv2.merge([l, aa, bb]), cv2.COLOR_LAB2BGR)
    if cfg["sharpen"] > 0:
        blur = cv2.GaussianBlur(frame, (0, 0), 1.2)
        frame = cv2.addWeighted(frame, 1 + cfg["sharpen"], blur, -cfg["sharpen"], 0)
    return frame


def frames(cap):
    while True:
        ok, f = cap.read()
        if not ok:
            return
        yield f


cap = cv2.VideoCapture(a.video_in)
fps = cap.get(cv2.CAP_PROP_FPS)
cv2.setNumThreads(1)  # parallelism comes from the process pool
tmp = tempfile.mkdtemp()
raw = os.path.join(tmp, "enh.mp4")
out = None
n = 0
pool = Pool(os.cpu_count())
for f in pool.imap(enhance, frames(cap), chunksize=4):
    if out is None:
        out = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), fps, (f.shape[1], f.shape[0]))
    out.write(f)
    n += 1
out.release()
pool.close()

vf = []
if a.stabilize:
    trf = os.path.join(tmp, "t.trf")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", raw, "-vf",
                    f"vidstabdetect=shakiness=6:result={trf}", "-f", "null", "-"], check=True)
    vf = ["-vf", f"vidstabtransform=input={trf}:smoothing=20:zoom=3"]
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", raw, "-i", a.video_in,
                "-map", "0:v", "-map", "1:a?", *vf, "-c:v", "libx264", "-crf", "18",
                "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart",
                a.video_out], check=True)
print(f"enhanced {n} frames with {a.profile} {cfg}"
      + (" +upscale" if a.upscale != 1 else "") + (" +stabilize" if a.stabilize else ""))
