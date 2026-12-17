# vehicle-speed

Estimates vehicle speeds from a traffic video (including hand-held phone video) and
renders an annotated copy. Not part of `git gtr`; kept here as a standalone tool.

## Pipeline

```bash
pip install ultralytics lap opencv-python numpy
cd vehicle-speed

# optional: improve the image first (keeps geometry, frame count and fps)
python3 enhance.py input.mp4 enhanced.mp4 --profile backlight

# 1. detect + track + camera-motion (downloads yolo26m.pt on first run)
python3 detect.py input.mp4 out/dets.pkl <ref_frame>

# 2. speeds + annotated video + CSVs
python3 render.py input.mp4 out/dets.pkl calibrations/<video>.json out/

# add the original audio back
ffmpeg -i out/annotated.mp4 -i input.mp4 -map 0:v -map 1:a? -c:v libx264 -crf 20 \
  -pix_fmt yuv420p -c:a copy final.mp4
```

## Calibration

Each camera position needs a JSON in `calibrations/`: four pixel points in `ref_frame`
on two lane lines one lane apart, at two dash starts two dash periods apart, plus the
lane width and dash period in metres, the kerb position and the valid zone. Without a
measured distance on the road, speeds are estimates (about ±20%).

## Agents

- `.claude/agents/video-enhancer.md` - diagnoses and improves image quality, proves it
  with before/after frames and detection metrics.
- `.claude/agents/traffic-results-analyst.md` - validates and interprets `tracks.csv` /
  `samples.csv`, writes the detailed report; reads plates / make / model only after the
  user approves.
