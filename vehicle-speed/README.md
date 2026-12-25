# vehicle-speed

Estimates vehicle speeds from a traffic video (including hand-held phone video) and
renders an annotated copy. Not part of `git gtr`; kept here as a standalone tool.

## Pipeline

```bash
pip install ultralytics lap opencv-python numpy openvino pandas matplotlib tabulate fast-plate-ocr onnxruntime scikit-image
cd vehicle-speed

# optional: measure image quality, improve it, check the effect on detection
python3 diagnose.py input.mp4
python3 enhance.py input.mp4 enhanced.mp4 --profile backlight
python3 diagnose.py input.mp4 enhanced.mp4 --detect

# 1. detect + track + camera-motion (downloads yolo26m.pt on first run)
python3 detect.py input.mp4 out/dets.pkl <ref_frame>

# 2. speeds + annotated video + CSVs
python3 render.py input.mp4 out/dets.pkl calibrations/<video>.json out/

# 3. validation + summary + out/report.md
python3 analyze.py out/ calibrations/<video>.json

# 4. licence plates (only with the user's approval)
python3 plates.py input.mp4 out/samples.csv out/
python3 plate_ocr.py frame_or_photo.jpg x1,y1,x2,y2   # OCR double-check (fast-plate-ocr)
python3 plate_ocr.py photo.jpg --vehicle x1,y1,x2,y2  # find + straighten the plate inside a vehicle box
python3 vehicle_card.py photo.jpg x1,y1,x2,y2 card.png --field "יצרן=Toyota|95%"   # per-vehicle summary card

# any image or non-traffic video: general / specific detection + distance estimate
python3 detect_media.py photo.jpg out_media/ [--classes person,car] [--occupants]

# add the original audio back
ffmpeg -i out/annotated.mp4 -i input.mp4 -map 0:v -map 1:a? -c:v libx264 -crf 20 \
  -pix_fmt yuv420p -c:a copy final.mp4
```

## Speed (4 CPU cores, 291 frames of 720p)

| step | time |
|---|---|
| detect.py (OpenVINO, exported once on first run) | ~60 s (PyTorch: ~150 s) |
| enhance.py backlight / rain / plates | ~10 s |
| render.py + analyze.py | ~5 s |

## Calibration

Each camera position needs a JSON in `calibrations/`: four pixel points in `ref_frame`
on two lane lines one lane apart, at two dash starts two dash periods apart, plus the
lane width and dash period in metres, the kerb position and the valid zone. Without a
measured distance on the road, speeds are estimates (about ±20%).

## Agents (when each runs)

1. `video-enhancer` - before detection, only when the video is dark, backlit, noisy or
   blurry; or later, for plate reading. Uses `diagnose.py` + `enhance.py`.
2. calibration + `detect.py` + `render.py` - done by the main session.
3. `traffic-results-analyst` - after `render.py`. Uses `analyze.py`, explains failures,
   writes the report.
4. `plate-reader` - only after the user approves plate reading. Uses `plates.py` (finds the
   yellow plate per vehicle, aligns and median-stacks the 12 best frames) and reads what is
   visible, marking unclear characters with `?`. Needs plates ≥30 px wide; ≥80 px to be reliable.

All run on the `sonnet` model and work from script output instead of raw files, to keep
token use low.

## Using it from other chats

See `USAGE_HE.md`. Build the claude.ai skill upload with:

```bash
Z=$(mktemp -d)/media-analysis; mkdir -p $Z/scripts/calibrations $Z/agents
cp .claude/skills/media-analysis/SKILL.md vehicle-speed/USAGE_HE.md $Z/
cp vehicle-speed/*.py $Z/scripts/; cp vehicle-speed/calibrations/*.json $Z/scripts/calibrations/
cp .claude/agents/*.md $Z/agents/
(cd $(dirname $Z) && zip -qr media-analysis.zip media-analysis)
```
