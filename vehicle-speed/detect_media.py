#!/usr/bin/env python3
"""General detection for any image or video (not only traffic).

Usage: detect_media.py MEDIA OUT_DIR [--classes car,person,...] [--conf 0.35]
                       [--hfov 69.4] [--every N]

Image: annotated.jpg, objects.json (class, conf, box, distance estimate) and
crops/ of the largest objects. Video: the same per sampled frame (every N
frames, default 1 s) plus a count summary. Distance is a pinhole estimate from
the object's typical height and the camera's field of view (--hfov, degrees,
along the image's long side; 69.4 = iPhone main camera at 1x). Expect +-30%;
use a road calibration for anything better.
"""
import argparse
import json
import os
from collections import Counter

import cv2
import numpy as np
from ultralytics import YOLO, settings

settings.update({"sync": False})

# typical heights in metres, used for the distance estimate
HEIGHT_M = {"person": 1.7, "car": 1.5, "truck": 3.0, "bus": 3.2, "motorcycle": 1.2,
            "bicycle": 1.1, "dog": 0.6, "traffic light": 1.0, "stop sign": 0.75}

ap = argparse.ArgumentParser()
ap.add_argument("media")
ap.add_argument("out_dir")
ap.add_argument("--classes")
ap.add_argument("--conf", type=float, default=0.35)
ap.add_argument("--hfov", type=float, default=69.4)
ap.add_argument("--every", type=int)
a = ap.parse_args()
os.makedirs(os.path.join(a.out_dir, "crops"), exist_ok=True)

here = os.path.dirname(os.path.abspath(__file__))
ov = os.path.join(here, "yolo26m_openvino_model")
model = YOLO(ov if os.path.isdir(ov) else os.path.join(here, "yolo26m.pt"), task="detect")
names = model.names
cls_ids = None
if a.classes:
    want = {c.strip() for c in a.classes.split(",")}
    cls_ids = [i for i, n in names.items() if n in want]


def analyse(frame, tag):
    h, w = frame.shape[:2]
    f_px = (max(h, w) / 2) / np.tan(np.radians(a.hfov) / 2)
    r = model(frame, imgsz=1280, conf=a.conf, classes=cls_ids, verbose=False)[0]
    objs = []
    for (x1, y1, x2, y2), c, cf in zip(r.boxes.xyxy.tolist(), r.boxes.cls.int().tolist(),
                                       r.boxes.conf.tolist()):
        n = names[c]
        d = round(f_px * HEIGHT_M[n] / max(y2 - y1, 1), 1) if n in HEIGHT_M else None
        objs.append(dict(cls=n, conf=round(cf, 2), box=[int(x1), int(y1), int(x2), int(y2)],
                         distance_m=d))
    objs.sort(key=lambda o: -(o["box"][2] - o["box"][0]) * (o["box"][3] - o["box"][1]))
    ann = frame.copy()
    for i, o in enumerate(objs):
        x1, y1, x2, y2 = o["box"]
        cv2.rectangle(ann, (x1, y1), (x2, y2), (0, 200, 0), 2)
        lab = f"{i} {o['cls']}" + (f" ~{o['distance_m']}m" if o["distance_m"] else "")
        cv2.putText(ann, lab, (x1, max(y1 - 5, 12)), cv2.FONT_HERSHEY_DUPLEX, 0.5,
                    (0, 255, 0), 1, cv2.LINE_AA)
        if i < 8:
            cv2.imwrite(os.path.join(a.out_dir, "crops", f"{tag}_{i}_{o['cls']}.jpg"),
                        frame[y1:y2, x1:x2])
    cv2.imwrite(os.path.join(a.out_dir, f"{tag}_annotated.jpg"), ann)
    return objs


img = cv2.imread(a.media)
if img is not None:
    result = {"type": "image", "objects": analyse(img, "image")}
else:
    cap = cv2.VideoCapture(a.media)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    every = a.every or int(round(fps))
    per_frame, i = {}, 0
    while cap.grab():
        if i % every == 0:
            per_frame[i] = analyse(cap.retrieve()[1], f"f{i:05d}")
        i += 1
    peak = {}
    for objs in per_frame.values():
        for k, v in Counter(o["cls"] for o in objs).items():
            peak[k] = max(peak.get(k, 0), v)
    result = {"type": "video", "frames": i, "fps": fps, "sampled_every": every,
              "max_simultaneous": peak, "per_frame": per_frame}

json.dump(result, open(os.path.join(a.out_dir, "objects.json"), "w"), ensure_ascii=False, indent=1)
objs = result.get("objects") or [o for v in result["per_frame"].values() for o in v]
print(json.dumps({"type": result["type"], "counts": Counter(o["cls"] for o in objs),
                  "nearest": sorted([o for o in objs if o["distance_m"]],
                                    key=lambda o: o["distance_m"])[:5]}, ensure_ascii=False))
print("out:", a.out_dir)
