#!/usr/bin/env python3
"""Stage 1: detect + track vehicles, and estimate camera motion per frame.

Saves a pickle with, per frame: list of (track_id, cls, conf, x1, y1, x2, y2)
and the homography mapping that frame onto the reference frame.
"""
import pickle
import sys

import os

import cv2
import numpy as np
from ultralytics import YOLO, settings

settings.update({"sync": False})  # no analytics calls

VIDEO_IN = sys.argv[1]
OUT_PKL = sys.argv[2]
REF_FRAME = int(sys.argv[3]) if len(sys.argv) > 3 else 282
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolo26m.pt")
# OpenVINO export runs ~3x faster on CPU than PyTorch; made once, then reused.
OV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolo26m_openvino_model")
if not os.path.isdir(OV_PATH):
    try:
        YOLO(MODEL_PATH).export(format="openvino", imgsz=1280, verbose=False)
    except Exception as e:  # openvino not installed: fall back to PyTorch
        print("OpenVINO export unavailable, using PyTorch:", e)
VEHICLE_CLASSES = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}

model = YOLO(OV_PATH if os.path.isdir(OV_PATH) else MODEL_PATH, task="detect")
cap = cv2.VideoCapture(VIDEO_IN)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

dets = []
pair_h = []  # homography mapping frame i -> frame i-1
prev_gray = None
idx = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    res = model.track(frame, persist=True, tracker="bytetrack.yaml",
                      classes=list(VEHICLE_CLASSES), imgsz=1280,
                      conf=0.35, iou=0.5, verbose=False)[0]
    fd = []
    if res.boxes is not None and res.boxes.id is not None:
        for b, tid, c, cf in zip(res.boxes.xyxy.cpu().numpy(),
                                 res.boxes.id.int().cpu().tolist(),
                                 res.boxes.cls.int().cpu().tolist(),
                                 res.boxes.conf.cpu().tolist()):
            fd.append((tid, c, cf, *map(float, b)))
    dets.append(fd)

    # Camera motion: track static background features, ignoring vehicles.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if prev_gray is None:
        pair_h.append(np.eye(3))
    else:
        mask = np.full(gray.shape, 255, np.uint8)
        for d in dets[-2] + fd:
            x1, y1, x2, y2 = map(int, d[3:])
            cv2.rectangle(mask, (x1 - 10, y1 - 10), (x2 + 10, y2 + 10), 0, -1)
        p0 = cv2.goodFeaturesToTrack(prev_gray, 800, 0.01, 8, mask=mask)
        H = np.eye(3)
        if p0 is not None and len(p0) >= 12:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None,
                                                 winSize=(21, 21), maxLevel=3)
            good = st.ravel() == 1
            if good.sum() >= 12:
                Hc, _ = cv2.findHomography(p1[good], p0[good], cv2.RANSAC, 2.0)
                if Hc is not None:
                    H = Hc
        pair_h.append(H)
    prev_gray = gray
    idx += 1
    if idx % 20 == 0:
        print(f"{idx}/{total}", flush=True)

# Chain pairwise homographies into frame -> reference-frame maps.
n = len(pair_h)
to_first = [np.eye(3)]
for i in range(1, n):
    to_first.append(to_first[-1] @ pair_h[i])
ref_inv = np.linalg.inv(to_first[REF_FRAME])
to_ref = [ref_inv @ h for h in to_first]

with open(OUT_PKL, "wb") as f:
    pickle.dump({"dets": dets, "to_ref": to_ref, "fps": cap.get(cv2.CAP_PROP_FPS),
                 "ref": REF_FRAME, "names": VEHICLE_CLASSES}, f)
print("done", n)
