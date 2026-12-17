#!/usr/bin/env python3
"""Stage 2: compute speeds from cached tracks, render the annotated video,
and write the raw measurements for analysis.

Usage: render.py VIDEO_IN DETS_PKL CALIB_JSON OUT_DIR

Writes to OUT_DIR:
  annotated.mp4  - video with boxes, labels, speed bars and legend (no audio)
  samples.csv    - one row per vehicle per frame (position, speed, flags)
  tracks.csv     - one row per vehicle (summary)
"""
import csv
import json
import os
import pickle
import sys
from collections import defaultdict, deque

import cv2
import numpy as np

VIDEO_IN, PKL, CALIB, OUT_DIR = sys.argv[1:5]
os.makedirs(OUT_DIR, exist_ok=True)
cal = json.load(open(CALIB))

LANE_W = cal["lane_w_m"]
P = cal["dash_period_m"]
SRC = np.float32(cal["src_px"])
DST = np.float32([[0, 0], [LANE_W, 0], [LANE_W, 2 * P], [0, 2 * P]])
H_ROAD = cv2.getPerspectiveTransform(SRC, DST)
KERB_X_M = cal.get("kerb_x_m", 1e9)
KERB_MARGIN_M = cal.get("kerb_margin_m", 0.5)
MIN_ALONG_M, MAX_ALONG_M = cal.get("valid_along_m", [-15, 32])
MIN_LATERAL_M = cal.get("valid_left_m", -10)

WINDOW = 30            # frames kept per track for the speed estimate
LAG = 15               # displacement lag in frames (0.25 s at 60 fps)
MIN_TRACK_FRAMES = 20  # frames before a speed is shown
EDGE = 25              # px; boxes this close to the frame edge are clipped
MAX_PLAUSIBLE_KPH = 150
MIN_PLAUSIBLE_KPH = 2
SPEED_GREEN, SPEED_YELLOW = 60, 100

data = pickle.load(open(PKL, "rb"))
dets, to_ref, fps, names = data["dets"], data["to_ref"], data["fps"], data["names"]


def to_world(pt, fi):
    w = H_ROAD @ to_ref[fi] @ np.array([pt[0], pt[1], 1.0])
    return w[0] / w[2], w[1] / w[2]


def speed_color(kph):
    if kph < SPEED_GREEN:
        return (0, 200, 0)
    if kph < SPEED_YELLOW:
        return (0, 200, 255)
    return (0, 50, 255)


def draw_label(frame, text, x, y, color, scale=0.55, th=1):
    (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, th)
    y = max(y, tht + 6)
    cv2.rectangle(frame, (x - 3, y - tht - 4), (x + tw + 3, y + base), (20, 20, 20), -1)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, color, th, cv2.LINE_AA)


hist = defaultdict(lambda: deque(maxlen=WINDOW))
smooth, seen = {}, defaultdict(int)
track_class = {}
samples = []

cap = cv2.VideoCapture(VIDEO_IN)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter(os.path.join(OUT_DIR, "annotated.mp4"),
                      cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

for fi, fd in enumerate(dets):
    ok, frame = cap.read()
    if not ok:
        break
    for tid, cls, conf, x1, y1, x2, y2 in fd:
        gx, gy = to_world(((x1 + x2) / 2, y2), fi)
        if gx > KERB_X_M + KERB_MARGIN_M:
            continue  # beyond the kerb: sidewalk / wall, not this road
        name = names.get(cls, "Vehicle")
        track_class[tid] = name
        seen[tid] += 1
        hist[tid].append((fi / fps, gx, gy))
        clipped = x1 < EDGE or x2 > w - EDGE or y2 > h - EDGE
        if clipped:
            hist[tid].clear()
            seen[tid] = 0
            smooth.pop(tid, None)
        in_zone = MIN_ALONG_M <= gy <= MAX_ALONG_M and gx >= MIN_LATERAL_M
        kph = None
        hs = hist[tid]
        if seen[tid] >= MIN_TRACK_FRAMES and len(hs) >= 10 and in_zone:
            arr = np.array(hs)
            lag = min(LAG, len(arr) - 1)
            dxy = arr[lag:, 1:] - arr[:-lag, 1:]
            dt = arr[lag:, 0] - arr[:-lag, 0]
            raw = float(np.median(np.hypot(dxy[:, 0], dxy[:, 1]) / dt) * 3.6)
            if raw <= MAX_PLAUSIBLE_KPH:
                s = 0.85 * smooth.get(tid, raw) + 0.15 * raw
                smooth[tid] = s
                kph = s if s >= MIN_PLAUSIBLE_KPH else 0.0
        samples.append([fi, round(fi / fps, 3), tid, name, round(conf, 3),
                        int(x1), int(y1), int(x2), int(y2), round(gx, 2), round(gy, 2),
                        int(clipped), int(in_zone), "" if kph is None else round(kph, 1)])

        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        if kph is None:
            cv2.rectangle(frame, p1, p2, (230, 230, 230), 1)
            draw_label(frame, name, p1[0], p1[1] - 6, (240, 240, 240))
        else:
            col = speed_color(kph)
            cv2.rectangle(frame, p1, p2, col, 2)
            draw_label(frame, f"{name} ({kph:.0f} km/h)", p1[0], p1[1] - 6, col)
            bar = int((x2 - x1) * min(kph / SPEED_YELLOW, 1.0))
            cv2.rectangle(frame, (p1[0], p2[1] + 3), (p1[0] + bar, p2[1] + 7), col, -1)

    for i, (txt, col) in enumerate([("< 60 km/h", speed_color(0)),
                                    ("60-100 km/h", speed_color(70)),
                                    ("> 100 km/h", speed_color(120))]):
        y = h - 70 + i * 22
        cv2.rectangle(frame, (12, y - 12), (26, y + 2), col, -1)
        cv2.putText(frame, txt, (32, y), cv2.FONT_HERSHEY_DUPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
    out.write(frame)
out.release()

with open(os.path.join(OUT_DIR, "samples.csv"), "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["frame", "t_s", "track_id", "class", "conf", "x1", "y1", "x2", "y2",
                 "world_x_m", "world_y_m", "clipped", "in_zone", "kph"])
    wr.writerows(samples)

by_tid = defaultdict(list)
for s in samples:
    by_tid[s[2]].append(s)
with open(os.path.join(OUT_DIR, "tracks.csv"), "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["track_id", "class", "first_s", "last_s", "frames", "frames_with_speed",
                 "avg_kph", "max_kph", "mean_world_x_m", "lane_from_kerb"])
    for tid, rows in sorted(by_tid.items()):
        k = [r[13] for r in rows if r[13] != ""]
        mx = float(np.mean([r[9] for r in rows]))
        lane = int((KERB_X_M - mx) // LANE_W) + 1 if KERB_X_M < 1e8 else ""
        wr.writerow([tid, track_class[tid], rows[0][1], rows[-1][1], len(rows), len(k),
                     round(float(np.mean(k)), 1) if k else "",
                     round(float(np.max(k)), 1) if k else "", round(mx, 2), lane])
print("rendered", fi + 1, "frames;", len(by_tid), "tracks")
