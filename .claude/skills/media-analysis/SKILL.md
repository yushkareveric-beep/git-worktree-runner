---
name: media-analysis
description: Analyse a video or image the user sends - vehicle speed, licence plates, make/model, distance, counting, drivers / people inside vehicles, general or specific object detection, image enhancement. Use whenever a video or photo arrives with a question about what is in it, or the user types /media-analysis.
---

# Media analysis router

Reply in Hebrew unless the user writes otherwise. Scripts live in `vehicle-speed/`
(in an uploaded copy of this skill: `scripts/`). Agents are in `.claude/agents/` (uploaded copy:
`agents/`; where subagents do not exist, follow that file's steps yourself).

## 0. User preferences (set by the user - apply every time)
- Answer: a short table, one row per identification: result + confidence score (%).
- Proof: ONE summary image per analysis (all crops/enlargements on one sheet).
- Plates: ask before reading, every time, offering "all vehicles" or "vehicles I choose"
  (list the vehicles, e.g. "white Toyota / dark SUV"). Read only what the user approves.
- Plates: always run the OCR double-check `plate_ocr.py IMAGE --vehicle x1,y1,x2,y2 ...`
  (vehicle boxes from objects.json: it finds, straightens and reads the plate; or give plate
  boxes without --vehicle) next to your visual reading. A plate under 60 px wide is a hint only. A character is certain only if your reading and the OCR consensus agree;
  otherwise mark it `?` or give the visual reading with lower confidence.
- Vehicle card (rule): for EVERY vehicle identified, send one card made with
  `python3 vehicle-speed/vehicle_card.py MEDIA x1,y1,x2,y2 OUT.png --title "..." --field "יצרן=...|95%" ...`
  Right half = the whole vehicle framed tightly and enhanced (the script does it); left half = data. Default fields: יצרן, לוחית,
  דגם, צבע, שנתון, סוג כלי (unknown ones show "לא זוהה"). Give the colour you see (automatic
  colour is only a hint); year = the model generation's range unless a badge shows more. For a
  video, use the sharpest frame of the vehicle. Plates on the card only after the user approved.
- When results are summarised in cards: send only the cards, with no tables or extra text
  around them (at most one line saying the cards are attached).
- Every card shows "-  סודי  -" in bold at the top centre on a transparent background and, at the bottom centre, the notice
  "התוכן של המסמך מכיל מידע פרטי רגיש. אין להעבירו לגורם אחר, או לגורמי צד שלישי." (the script adds both).
- Score guide: plate = share of characters certain (both agree) x clarity; make = logo visible 90-95,
  design cues only 50-80; model = 85-95 with clear design cues, generation/trim lower.

## 1. Setup (once per session, ~1 min)
`pip install -q ultralytics lap openvino pandas matplotlib tabulate fast-plate-ocr onnxruntime scikit-image`. The first detection
run downloads `yolo26m.pt` (GitHub) and exports the OpenVINO model.

## 2. Classify the media
- **Traffic video**: a road with moving vehicles.
- **Other video**: anything else (people, animals, a parking lot, dashcam...).
- **Image**: a single photo or screenshot.
Get duration, fps and resolution with ffprobe. If resolution is below 1080p and the request
needs plates or fine detail, say once that the original file would give better results.

## 3. Route the request (several can be combined)

| request | media | do |
|---|---|---|
| image quality poor / "improve" | video | `video-enhancer` agent |
| speed | traffic video | calibrate (§4) → `detect.py` → `render.py` → `traffic-results-analyst` agent |
| distance | traffic video with calibration | `samples.csv` world_x/world_y (±10-20%) |
| distance | other video / image | `detect_media.py` distance estimate (±30%; say so) |
| general detection / counting | any | `detect_media.py MEDIA OUT` (video: one frame per second) |
| specific object ("red car", "person with bag") | any | `detect_media.py --classes <coco names>`, then view the annotated image or crops to check the attribute |
| make / model | any | crops from `detect_media.py` or `plates_sheet.png`; confidence high/medium/low with the visual cue |
| driver / people in a vehicle | any | `detect_media.py MEDIA OUT --occupants` (video: add `--every N`), then view the `*_occupants.jpg` crops of vehicles marked `occ:` and confirm each one yourself |
| licence plate | video | ask approval first → `render.py` output → `plate-reader` agent |
| licence plate | image | ask approval first → crop the yellow plate, enlarge, read; `?` for unclear characters |

People in vehicles: report presence, count, position (driver seat / passenger / rider) and
visible behaviour the user asks about (e.g. phone in hand, seatbelt) only. Never identify who a
person is, never describe facial features for identification, never match faces to names or
photos. Detections are heuristic: posters, reflections and headrests cause false positives, and
tinted or glaring glass hides people - report "not visible" rather than "empty".

Plates are personal data: always get explicit approval in the chat before reading them, keep
them in local files, never look them up or send them anywhere.

## 4. Calibrating a new traffic video (main session, needed for speed)
1. Pick a steady reference frame; draw a 50 px grid on the road area at 2x zoom and view it once.
2. Read two lane lines one lane apart and two dash starts on them; ask the user for the number of
   lanes, and for any known distance (that turns ±20% into ±5%).
3. Write `vehicle-speed/calibrations/<video>.json` like `IMG_0508.json`; set `kerb_x_m` from the
   road edge (ask the user to mark non-road areas if unclear).
4. Check: kerb at a whole number of lanes, stopped vehicles near 0 km/h.

## 5. Token and speed rules
- Run scripts and read their compact output; never Read a whole CSV, video or frame sequence.
- View at most one composite image per step (grid, sheet, annotated frame).
- Use the OpenVINO model (the scripts do this automatically); test on 2 s before long clips.

## 6. Deliver
Send the result files (annotated video/image, report) with SendUserFile when available,
then a short summary: what was found, how reliable it is, what would improve it.

## Recommended capture (tell the user when results are limited by the media)
- Video: tripod or a steady rest, 4K or 1080p at 30-60 fps, 20+ seconds, the original file
  (AirDrop / Google Drive / Files at "actual size"), road seen at an angle from above.
- For speed: include a known distance (two poles, crosswalk stripes) and say the lane count.
- For plates: vehicles within ~15 m, sun behind the camera, plate ≥80 px wide in the frame.
- Image: highest resolution, no zoom-in screenshots, object filling ≥1/10 of the frame.
