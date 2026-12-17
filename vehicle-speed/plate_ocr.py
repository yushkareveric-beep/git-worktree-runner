#!/usr/bin/env python3
"""OCR double-check for a licence plate crop.

Usage: plate_ocr.py IMAGE x1,y1,x2,y2 [x1,y1,x2,y2 ...]

For each plate box it builds three enhancements (CLAHE, green channel + CLAHE,
green channel + Richardson-Lucy deblur + CLAHE), runs the offline plate OCR
model (fast-plate-ocr) on each, and prints the readings with per-character
confidence plus a consensus where a character is kept only if the variants
agree and its mean confidence is >= 0.6; otherwise it is '?'.

Tested: a sharp 90 px plate read identically in all variants (mean 0.92);
blurred 60-75 px plates gave inconsistent low-confidence output (<= 0.5),
which the consensus turns into '?'.
"""
import sys

import cv2
import numpy as np
from fast_plate_ocr import LicensePlateRecognizer
from skimage import restoration

ocr = LicensePlateRecognizer("cct-xs-v1-global-model")
img = cv2.imread(sys.argv[1])


def clahe(g):
    return cv2.createCLAHE(3.0, (4, 4)).apply(g)


def deblur(g):
    k = cv2.getGaussianKernel(9, 1.2)
    out = restoration.richardson_lucy(g.astype(float) / 255, k @ k.T, num_iter=20)
    return (out.clip(0, 1) * 255).astype(np.uint8)


def variants(c):
    u6 = cv2.resize(c, None, fx=6, fy=6, interpolation=cv2.INTER_LANCZOS4)
    u3 = cv2.resize(c, None, fx=3, fy=3, interpolation=cv2.INTER_LANCZOS4)
    return {
        "clahe": clahe(cv2.cvtColor(u6, cv2.COLOR_BGR2GRAY)),
        "green": clahe(cv2.split(u6)[1]),
        "green+deblur": clahe(cv2.resize(deblur(cv2.split(u3)[1]), None, fx=2, fy=2)),
    }


for spec in sys.argv[2:]:
    x1, y1, x2, y2 = map(int, spec.split(","))
    reads = []
    for name, v in variants(img[y1:y2, x1:x2]).items():
        p = ocr.run(cv2.cvtColor(v, cv2.COLOR_GRAY2RGB), return_confidence=True)[0]  # model takes 3 channels
        probs = np.array(p.char_probs, dtype=float)[: len(p.plate)]
        reads.append((p.plate, probs))
        print(f"{spec}\t{name}\t{p.plate}\tmean={probs.mean():.2f}\tmin={probs.min():.2f}")
    lens = [len(r[0]) for r in reads]
    n = max(set(lens), key=lens.count)
    same = [r for r in reads if len(r[0]) == n]
    cons = ""
    for i in range(n):
        chars = [r[0][i] for r in same]
        conf = float(np.mean([r[1][i] for r in same]))
        ok = len(same) >= 2 and len(set(chars)) == 1 and conf >= 0.6  # need 2+ agreeing variants
        cons += chars[0] if ok else "?"
    print(f"{spec}\tCONSENSUS\t{cons}\t({len(same)}/{len(reads)} variants agree on length)")
