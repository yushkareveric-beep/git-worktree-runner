---
name: plate-reader
description: Read licence plates (and make, model, colour, year, vehicle type) from a photo or traffic video the user sends. Use when the user asks to read / decode a plate, or types /plate-reader. Always asks for approval before reading.
---

# Plate reader

Reply in Hebrew. Scripts live in `vehicle-speed/` (in an uploaded copy of this skill: `scripts/`).
Setup once per session: `pip install -q ultralytics opencv-python-headless fast-plate-ocr onnxruntime scikit-image pillow`.

## 0. Approval (every time)
Before reading any plate, ask: read plates of **all vehicles** or **the vehicles I choose**?
Read nothing until the user answers. Then read only the approved vehicles.

## 1. Photo
1. Find vehicles: `python3 vehicle-speed/detect_media.py IMAGE OUT_DIR` → boxes in `objects.json`
   (photos run 3 passes - 640, 1280, 1280 augmented - and merge them).
2. For each approved vehicle: `python3 vehicle-speed/plate_ocr.py IMAGE --vehicle x1,y1,x2,y2`
   finds the yellow plate (by its character edges), straightens it, reads 18 variants and votes.
   If it finds no plate, give the plate box yourself (without --vehicle).
   Under 60 px wide the output is a hint only; then say the plate is too small.
3. Read the plate yourself from the crop. A character is certain only when your reading and the
   OCR consensus agree; `?` for every character you cannot see.

## 2. Traffic video
1. Detect and render first (see the media-analysis skill), producing `samples.csv`.
2. `python3 vehicle-speed/plates.py VIDEO OUT_DIR/samples.csv OUT_DIR [--top N] [--tracks ids]`
   → `plates_sheet.png` (original | aligned median stack | contrast). View it once.
3. If no plate is ≥30 px wide: report that the resolution is too low and ask for the original file.
4. OCR double-check each plate on its best frame with `plate_ocr.py` (same rules).

## 3. Rules for readings
- Israeli formats: `NN-NNN-NN` (7 digits) or `NNN-NN-NNN` (8). The format only places separators,
  it never fills in a digit. Never complete a partial plate.
- Score each plate (%): ≥80 only when the plate is ≥80 px wide, all characters clear and OCR agrees.
- Reflections or stickers → "false detection".
- Make / model / generation from logo, lights and shape, each with a score.

## 4. Deliver: cards only
For every vehicle: `python3 vehicle-speed/vehicle_card.py IMAGE x1,y1,x2,y2 OUT.png --title "..."
--field "יצרן=...|95%" --field "לוחית=...|98%" --field "דגם=...|90%" --field "צבע=...|95%"
--field "שנתון=...|60%" --field "סוג כלי=...|95%"` (for a video, save the sharpest frame first).
The card frames and enhances the whole vehicle, adds "-  סודי  -" on top and the confidentiality
notice at the bottom. Send only the cards, no tables or extra text.

## Privacy and integrity
- Plates are personal data: local files only. Never search, look up or send a plate anywhere.
- No generative / AI super-resolution: it invents characters. Classical enhancement only.
- People in vehicles: presence and count only, never who they are.
