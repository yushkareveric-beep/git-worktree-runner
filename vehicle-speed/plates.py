#!/usr/bin/env python3
"""Find and enhance licence plates for tracked vehicles (Israeli yellow plates).

Usage: plates.py VIDEO SAMPLES_CSV OUT_DIR [--top N] [--min-width PX] [--tracks 1,2,3]

For each vehicle (largest first) it locates the yellow plate in every frame,
ranks the sightings by width x sharpness, aligns the best 12 with ECC and
median-stacks them (multi-frame noise reduction, no generated detail).

Writes OUT_DIR/plates.csv (track, best frame, plate size in px, readability)
and OUT_DIR/plates_sheet.png: one row per readable-size plate showing
vehicle | original | stacked | contrast-enhanced grey. Only plates at least --min-width
px wide are stacked; smaller ones are listed as "too small".
"""
import argparse
import csv
import os

import cv2
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("samples")
ap.add_argument("out_dir")
ap.add_argument("--top", type=int, default=10)
ap.add_argument("--min-width", type=int, default=30)
ap.add_argument("--tracks")
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)

s = pd.read_csv(a.samples)
s = s[s["class"] != "Bus"]
s["area"] = (s.x2 - s.x1) * (s.y2 - s.y1)
if a.tracks:
    tids = [int(t) for t in a.tracks.split(",")]
else:
    cnt = s.groupby("track_id").frame.count()
    s2 = s[s.track_id.isin(cnt[cnt >= 15].index)]
    tids = s2.groupby("track_id").area.max().nlargest(a.top).index.tolist()

need = set(s[s.track_id.isin(tids)].frame)
cap = cv2.VideoCapture(a.video)
frames, i = {}, 0
last = max(need) if need else -1
while i <= last:
    if not cap.grab():  # grab() skips retrieving / converting frames we do not use
        break
    if i in need:
        frames[i] = cap.retrieve()[1]
    i += 1


def find_plate(f, x1, y1, x2, y2):
    box = f[y1:y2, x1:x2]
    if box.size == 0:
        return None
    m = cv2.inRange(cv2.cvtColor(box, cv2.COLOR_BGR2HSV), (12, 60, 80), (38, 255, 255))
    m[: int(m.shape[0] * 0.45)] = 0  # plates sit in the lower half of the box
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    best = None
    for k in range(1, n):
        bx, by, bw, bh, ar = st[k]
        fill = ar / float(bw * bh)  # plates are solid rectangles; reflections are slivers
        if ar >= 30 and fill >= 0.5 and 1.6 * bh <= bw <= 6 * bh and (best is None or bw > best[2]):
            best = (x1 + bx, y1 + by, bw, bh)
    return best


def stack(sightings, scale=8, pad=8):
    _, fr, px, py, pw, ph = sightings[0]
    ref = frames[fr][max(py - pad, 0):py + ph + pad, max(px - pad, 0):px + pw + pad]
    R = cv2.resize(ref, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC).astype(np.float32)
    A = 2  # alignment scale
    G = cv2.cvtColor(cv2.resize(ref, None, fx=A, fy=A, interpolation=cv2.INTER_CUBIC),
                     cv2.COLOR_BGR2GRAY).astype(np.float32)
    lift = np.diag([scale / A, scale / A, 1.0]).astype(np.float32)
    layers = [R]
    for _, f2, qx, qy, qw, qh in sightings[1:12]:
        c = cv2.getRectSubPix(frames[f2], (ref.shape[1], ref.shape[0]), (qx + qw / 2, qy + qh / 2))
        ca = cv2.cvtColor(cv2.resize(c, (G.shape[1], G.shape[0]), interpolation=cv2.INTER_CUBIC),
                          cv2.COLOR_BGR2GRAY).astype(np.float32)
        try:
            _, wm = cv2.findTransformECC(G, ca, np.eye(3, dtype=np.float32),
                                         cv2.MOTION_HOMOGRAPHY, (3, 100, 1e-5), None, 5)
        except cv2.error:
            continue  # sighting could not be aligned: leave it out
        c8 = cv2.resize(c, (R.shape[1], R.shape[0]), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        layers.append(cv2.warpPerspective(c8, lift @ wm @ np.linalg.inv(lift), (R.shape[1], R.shape[0]),
                                          flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP))
    med = np.median(layers, axis=0).astype(np.uint8)
    sharp = cv2.addWeighted(med, 2.0, cv2.GaussianBlur(med, (0, 0), 4), -1.0, 0)
    grey = cv2.createCLAHE(3.0, (4, 4)).apply(cv2.cvtColor(sharp, cv2.COLOR_BGR2GRAY))
    orig = cv2.resize(ref, (R.shape[1], R.shape[0]), interpolation=cv2.INTER_NEAREST)
    return np.hstack([orig, sharp, cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)]), len(layers)


def process(tid):
    sightings = []
    for _, r in s[s.track_id == tid].iterrows():
        p = find_plate(frames[int(r.frame)], int(r.x1), int(r.y1), int(r.x2), int(r.y2))
        if p:
            px, py, pw, ph = p
            g = cv2.cvtColor(frames[int(r.frame)][py:py + ph, px:px + pw], cv2.COLOR_BGR2GRAY)
            sightings.append((pw * np.log1p(cv2.Laplacian(g, cv2.CV_64F).var()), int(r.frame), *p))
    if not sightings:
        return [tid, "", "", "", 0, "no plate found"], None
    sightings.sort(reverse=True)
    width = max(x[4] for x in sightings)
    sightings = [x for x in sightings if x[4] >= 0.85 * width]  # only the closest views
    _, fr, _, _, pw, ph = sightings[0]
    if pw < a.min_width or ph < 10:
        return [tid, fr, pw, ph, len(sightings), "too small"], None
    tile, n = stack(sightings)
    # vehicle crop beside the plate, so make/model is read from the same image
    vr = s[(s.track_id == tid) & (s.frame == fr)].iloc[0]
    car = frames[fr][int(vr.y1):int(vr.y2), int(vr.x1):int(vr.x2)]
    car = cv2.resize(car, (int(car.shape[1] * tile.shape[0] / car.shape[0]), tile.shape[0]))
    tile = np.hstack([car, tile])
    tile = cv2.resize(tile, (1100, int(1100 * tile.shape[0] / tile.shape[1])))
    tile = cv2.copyMakeBorder(tile, 24, 4, 0, 0, cv2.BORDER_CONSTANT, 0)
    cv2.putText(tile, f"track {tid}  frame {fr}  {pw}x{ph}px  stacked {n}", (4, 18), 0, 0.55,
                (0, 255, 255), 1, cv2.LINE_AA)
    verdict = "readable size" if pw >= 80 else "partial at best"
    return [tid, fr, pw, ph, n, verdict], tile


from concurrent.futures import ThreadPoolExecutor

with ThreadPoolExecutor(os.cpu_count()) as ex:
    results = list(ex.map(process, tids))
rows = [r for r, _ in results]
tiles = [t for _, t in results if t is not None]

with open(os.path.join(a.out_dir, "plates.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["track_id", "best_frame", "plate_w_px", "plate_h_px", "frames_used", "verdict"])
    w.writerows(rows)
if tiles:
    cv2.imwrite(os.path.join(a.out_dir, "plates_sheet.png"), np.vstack(tiles))
for r in rows:
    print(*r, sep="\t")
print("sheet:", os.path.join(a.out_dir, "plates_sheet.png") if tiles else "none (no plate >= min width)")
