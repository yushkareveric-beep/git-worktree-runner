#!/usr/bin/env python3
"""Measure image quality of a video and, optionally, compare it with an enhanced copy.

Usage: diagnose.py VIDEO [ENHANCED] [--detect]

Prints one compact line of metrics per video (brightness, dark/bright clipping,
noise, sharpness, shake) and a suggested profile. With ENHANCED, also writes
compare.png (one side-by-side tile) next to ENHANCED; with --detect, runs the
detector on 6 matching frames of both and reports detections and mean confidence.
"""
import os
import sys

import cv2
import numpy as np

args = [a for a in sys.argv[1:] if not a.startswith("--")]
detect = "--detect" in sys.argv


def sample(path, n=6):
    cap = cv2.VideoCapture(path)
    tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for i in np.linspace(0, tot - 1, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            out.append(f)
    return out


def metrics(frames):
    g = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    y = np.concatenate([x.ravel() for x in g])
    noise = np.median([np.std(x.astype(float) - cv2.GaussianBlur(x, (5, 5), 0)) for x in g])
    sharp = np.median([cv2.Laplacian(x, cv2.CV_64F).var() for x in g])
    shake = np.median([np.abs(cv2.phaseCorrelate(np.float32(a), np.float32(b))[0]).sum()
                       for a, b in zip(g, g[1:])]) if len(g) > 1 else 0
    return dict(mean=round(float(y.mean()), 1), p5=int(np.percentile(y, 5)),
                p95=int(np.percentile(y, 95)), dark=round(float((y < 25).mean()), 3),
                bright=round(float((y > 240).mean()), 3), noise=round(float(noise), 2),
                sharp=round(float(sharp), 1), shake_px=round(float(shake), 1))


def suggest(m):
    if m["mean"] < 60:
        return "night"
    if m["noise"] > 4:
        return "rain"
    if m["bright"] > 0.03 or m["p95"] - m["p5"] > 200:
        return "backlight"
    return "plates" if m["sharp"] < 80 else "none needed"


a = sample(args[0])
ma = metrics(a)
print("orig", ma, "suggest:", suggest(ma))
if len(args) > 1:
    b = sample(args[1])
    print("enh ", metrics(b))
    tile = np.hstack([a[len(a) // 2], b[len(b) // 2]])
    path = os.path.join(os.path.dirname(os.path.abspath(args[1])), "compare.png")
    cv2.imwrite(path, cv2.resize(tile, None, fx=0.5, fy=0.5))
    print("compare:", path)
    if detect:
        from ultralytics import YOLO, settings
        settings.update({"sync": False})
        here = os.path.dirname(os.path.abspath(__file__))
        ov = os.path.join(here, "yolo26m_openvino_model")
        mp = ov if os.path.isdir(ov) else os.path.join(here, "yolo26m.pt")
        m = YOLO(mp, task="detect")
        for name, fr in (("orig", a), ("enh ", b)):
            c = [r.boxes.conf.cpu().numpy() for r in
                 (m(f, imgsz=1280, classes=[2, 3, 5, 7], conf=0.25, verbose=False)[0] for f in fr)]
            allc = np.concatenate(c) if c else np.array([])
            print(f"detect {name}: {len(allc) / len(fr):.1f}/frame, mean conf {allc.mean():.3f}")
