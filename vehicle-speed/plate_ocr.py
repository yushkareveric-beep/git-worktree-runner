#!/usr/bin/env python3
"""OCR double-check for a licence plate (v2).

Usage:
  plate_ocr.py IMAGE x1,y1,x2,y2 [...]                  # plate boxes
  plate_ocr.py IMAGE --vehicle x1,y1,x2,y2 [...]        # vehicle boxes: the plate is found inside
  options: --country il (default; digits only, 7 or 8) | any   --save DIR (rectified crops)

Pipeline per plate:
1. Locate (with --vehicle): yellow region in the lower 3/4 of the vehicle, aspect 2-7,
   fill >= 0.45, with character edges inside (vertical-edge density >= 0.3; lamp glow is smooth); scored by size, text
   and closeness to the 4.5:1 plate shape.
2. Rectify: the yellow region's rotated rectangle is warped to a level 4.6:1 plate, so a
   tilted plate reaches the model straight. Without a yellow outline the box is used as is.
3. 9 enhancement variants (scale x4/x6/x8, CLAHE, green channel, gamma, unsharp, bilateral,
   Richardson-Lucy deblur) on both the rectified and the raw crop, each read by the offline
   model (fast-plate-ocr).
4. Israeli plates hold digits only: look-alike letters are mapped (O/D/Q->0, I/L/T->1 ...)
   and readings whose length is not 7 or 8 are dropped.
5. If fewer than half the readings agree on the length, the plate is unreadable.
6. Vote per position, weighted by confidence. A character is kept when >= 60% of the weight
   and >= 30% of all readings (at least 3) agree, and the raw and the rectified views each pick
   the same character on their own; otherwise '?'. Score = mean winning share x mean confidence.

7. A plate under 60 px wide gives a hint only: no character is certain.

Measured on 3 test plates: 77 px sharp plate 223-97-003 read in 18/18 readings (score 0.95,
v1 0.92 in 3/3); 52 px blurred plate and a 118 px compressed taxi plate stay '?'.
Characters are never invented: '?' marks every doubt.
"""
import argparse
import os
from collections import defaultdict

import cv2
import numpy as np
from fast_plate_ocr import LicensePlateRecognizer
from skimage import restoration

ap = argparse.ArgumentParser()
ap.add_argument("image")
ap.add_argument("boxes", nargs="+")
ap.add_argument("--vehicle", action="store_true", help="boxes are vehicles; find the plate inside")
ap.add_argument("--country", default="il")
ap.add_argument("--save")
ap.add_argument("-v", "--verbose", action="store_true")
a = ap.parse_args()

ocr = LicensePlateRecognizer("cct-xs-v1-global-model")
img = cv2.imread(a.image)
H, W = img.shape[:2]
MIN_W = 60  # plate width in px below which no character is certain
LOOK = str.maketrans({"O": "0", "D": "0", "Q": "0", "U": "0", "I": "1", "L": "1", "T": "1",
                      "J": "1", "Z": "2", "S": "5", "B": "8", "G": "6", "A": "4"})


def yellow(c):
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (12, 90, 90), (38, 255, 255))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def find_plate(box):
    x1, y1, x2, y2 = box
    top = y1 + (y2 - y1) // 4
    c = img[top:y2, x1:x2]
    gray = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    best, best_s = None, 0.0
    for cnt in cv2.findContours(yellow(c), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bh < 8 or not 2 <= bw / bh <= 7 or cv2.contourArea(cnt) / (bw * bh) < 0.45:
            continue
        # a plate has characters: many vertical edges. Lamp glow and reflections are smooth
        # (measured: plates 0.39-0.60, glow / reflections <= 0.26)
        g = gray[by:by + bh, bx:bx + bw].astype(float)
        edges = float(np.abs(cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)).mean() / max(g.mean(), 1))
        if edges < 0.3:
            continue
        s = bw * bh * edges / (1 + abs(bw / bh - 4.5))
        if s > best_s:
            best, best_s = (bx, by, bw, bh), s
    if best is None:
        return None
    bx, by, bw, bh = best
    return x1 + bx, top + by, x1 + bx + bw, top + by + bh


def rectify(box):
    """Warp the plate's rotated rectangle to a level plate -> (image, plate width px);
    None if no yellow outline."""
    x1, y1, x2, y2 = box
    px, py = max(int((x2 - x1) * 0.15), 3), max(int((y2 - y1) * 0.3), 3)
    X1, Y1, X2, Y2 = max(x1 - px, 0), max(y1 - py, 0), min(x2 + px, W), min(y2 + py, H)
    c = img[Y1:Y2, X1:X2]
    cnts = cv2.findContours(yellow(c), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(cnt) < 0.3 * (x2 - x1) * (y2 - y1):
        return None
    rect = cv2.minAreaRect(cnt)
    (cx, cy), _, _ = rect
    pts = cv2.boxPoints(rect)
    edges = [pts[(i + 1) % 4] - pts[i] for i in range(2)]
    long_e = max(edges, key=np.linalg.norm)
    rw, rh = float(np.linalg.norm(long_e)), float(min(np.linalg.norm(e) for e in edges))
    ang = float(np.degrees(np.arctan2(long_e[1], long_e[0])))
    ang = (ang + 90) % 180 - 90  # long side to horizontal, never upside down
    if abs(ang) > 30:  # implausible tilt for a plate: do not rotate
        return None
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    rot = cv2.warpAffine(c, M, (c.shape[1], c.shape[0]), flags=cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REPLICATE)
    crop = cv2.getRectSubPix(rot, (int(rw * 1.12), int(rh * 1.25)), (cx, cy))  # margin: edge characters
    out_w = int(rw * 1.12)
    return cv2.resize(crop, (out_w, max(int(out_w / 4.6), 8)), interpolation=cv2.INTER_CUBIC), rw


def clahe(g):
    return cv2.createCLAHE(3.0, (4, 4)).apply(g)


def deblur(g):
    k = cv2.getGaussianKernel(9, 1.2)
    out = restoration.richardson_lucy(g.astype(float) / 255, k @ k.T, num_iter=20)
    return (out.clip(0, 1) * 255).astype(np.uint8)


def unsharp(g):
    return cv2.addWeighted(g, 1.8, cv2.GaussianBlur(g, (0, 0), 2), -0.8, 0)


def gamma(g, v):
    return (255 * (g / 255.0) ** v).astype(np.uint8)


def variants(c, tag):
    up = lambda f: cv2.resize(c, None, fx=f, fy=f, interpolation=cv2.INTER_LANCZOS4)
    u3, u4, u6, u8 = up(3), up(4), up(6), up(8)
    g6 = cv2.split(u6)[1]
    return {
        f"{tag}:clahe": clahe(cv2.cvtColor(u6, cv2.COLOR_BGR2GRAY)),
        f"{tag}:green": clahe(g6),
        f"{tag}:green+deblur": clahe(cv2.resize(deblur(cv2.split(u3)[1]), (g6.shape[1], g6.shape[0]))),
        f"{tag}:x4": clahe(cv2.split(u4)[1]),
        f"{tag}:x8": clahe(cv2.split(u8)[1]),
        f"{tag}:gamma0.7": clahe(gamma(g6, 0.7)),
        f"{tag}:gamma1.4": clahe(gamma(g6, 1.4)),
        f"{tag}:unsharp": unsharp(clahe(g6)),
        f"{tag}:bilateral": clahe(cv2.bilateralFilter(g6, 7, 40, 7)),
    }


def read(v):
    p = ocr.run(cv2.cvtColor(v, cv2.COLOR_GRAY2RGB), return_confidence=True)[0]
    txt = p.plate.replace("_", "")
    probs = np.array(p.char_probs, dtype=float)[: len(txt)]
    if a.country == "il":
        txt = txt.translate(LOOK)
        keep = [i for i, ch in enumerate(txt) if ch.isdigit()]
        txt, probs = "".join(txt[i] for i in keep), probs[keep]
    return txt, probs


def fmt(s):
    if a.country == "il" and len(s) == 7:
        return f"{s[:2]}-{s[2:5]}-{s[5:]}"
    if a.country == "il" and len(s) == 8:
        return f"{s[:3]}-{s[3:5]}-{s[5:]}"
    return s


for spec in a.boxes:
    box = tuple(map(int, spec.split(",")))
    if a.vehicle:
        found = find_plate(box)
        if found is None:
            print(f"{spec}\tNO PLATE FOUND (no yellow plate-shaped region)")
            continue
        box = found
    x1, y1, x2, y2 = box
    crops = {"raw": img[y1:y2, x1:x2]}
    r = rectify(box)
    plate_w = x2 - x1
    if r is not None:
        crops["rect"], plate_w = r[0], int(r[1])  # the yellow outline is the true plate width
    if a.save:
        os.makedirs(a.save, exist_ok=True)
        for k, c in crops.items():
            cv2.imwrite(os.path.join(a.save, f"plate_{x1}_{y1}_{k}.png"), c)
    reads = []
    for tag, c in crops.items():
        for name, v in variants(c, tag).items():
            txt, probs = read(v)
            reads.append((name, txt, probs))
    ok_len = (7, 8) if a.country == "il" else None
    lens = [len(t) for _, t, _ in reads if t and (ok_len is None or len(t) in ok_len)]
    where = ",".join(map(str, box))
    if not lens:
        print(f"{where}\tCONSENSUS\t?\tscore=0.00\t(no reading of valid length)")
        continue
    n = max(set(lens), key=lambda L: sum(float(p.mean()) for _, t, p in reads if len(t) == L))
    same = [(nm, t, p) for nm, t, p in reads if len(t) == n]
    if len(same) <= 0.5 * len(reads):  # the length itself is in doubt: positions do not line up
        print(f"{where}\tCONSENSUS\t{'?' * n}\tscore=0.00\t(only {len(same)}/{len(reads)} readings "
              f"agree on length {n}: unreadable)")
        continue
    need = max(3, int(np.ceil(0.3 * len(reads))))  # a few odd readings cannot make a character
    groups = {}
    for nm, t, pr in same:
        groups.setdefault(nm.split(":")[0], []).append((t, pr))
    groups = {g: v for g, v in groups.items() if len(v) >= 3}
    cons, shares, confs = "", [], []
    for i in range(n):
        w, cnt = defaultdict(float), defaultdict(int)
        for _, t, pr in same:
            w[t[i]] += pr[i]
            cnt[t[i]] += 1
        ch = max(w, key=w.get)
        share, conf = w[ch] / sum(w.values()), w[ch] / cnt[ch]
        shares.append(share)
        confs.append(conf)
        # the raw and the rectified crop are independent views: the model can be confidently
        # wrong on one blurred view (measured: '4' at 0.95 on an unreadable plate), so each
        # view's own winner must be the same character
        views = set()
        for v in groups.values():
            gw = defaultdict(float)
            for t, pr in v:
                gw[t[i]] += pr[i]
            views.add(max(gw, key=gw.get))
        ok = share >= 0.6 and cnt[ch] >= need and conf >= 0.5 and views <= {ch}
        cons += ch if ok else "?"
    score = float(np.mean(shares) * np.mean(confs))
    if plate_w < MIN_W:
        # below ~60 px the model fills blur with confident digits (measured: a 52 px plate read
        # '4' where a person sees '3'): no character counts as certain, the reading is a hint
        print(f"{where}\tCONSENSUS\t{fmt('?' * n)}\tscore=0.00\t(plate {plate_w} px wide < {MIN_W}: "
              f"too small; hint only: {fmt(cons)})")
    else:
        print(f"{where}\tCONSENSUS\t{fmt(cons)}\tscore={score:.2f}\t"
              f"({len(same)}/{len(reads)} readings of length {n}; plate {plate_w} px; "
              f"rectified={'rect' in crops})")
    if a.verbose:
        for nm, t, p in reads:
            print(f"    {nm:<20}{t:<10} " + " ".join(f"{x:.2f}" for x in p))
