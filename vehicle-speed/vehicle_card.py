#!/usr/bin/env python3
"""Summary card per identified vehicle (Hebrew, right-to-left).

Usage: vehicle_card.py IMAGE x1,y1,x2,y2 OUT.png [--field "label=value|score"] ...

Right half: the whole vehicle framed from the media and enhanced (enlarged,
denoised, local contrast, sharpened). Left half: its data, one row
per field: label, value and an optional confidence score (%). Default fields
(shown even when not given, as "לא זוהה"): יצרן, לוחית, דגם, צבע, שנתון, סוג כלי.
If no colour is given it is estimated from the body pixels and marked "הערכה": in
testing at night it was right for 2 of 5 cars, so give the colour you see whenever possible.
Every card carries "- סודי -" (bold, on a transparent band; output is RGBA PNG) at the top centre and a confidentiality notice at the bottom centre.
"""
import argparse

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
DEFAULT = ["יצרן", "לוחית", "דגם", "צבע", "שנתון", "סוג כלי"]
W, H = 1200, 600
SECRET = "-  סודי  -"
NOTICE = "התוכן של המסמך מכיל מידע פרטי רגיש. אין להעבירו לגורם אחר, או לגורמי צד שלישי."

ap = argparse.ArgumentParser()
ap.add_argument("image")
ap.add_argument("box")
ap.add_argument("out")
ap.add_argument("--field", action="append", default=[], help='"label=value|score"')
ap.add_argument("--title", default="כרטיס זיהוי רכב")
a = ap.parse_args()

img = cv2.imread(a.image)
x1, y1, x2, y2 = map(int, a.box.split(","))
crop = img[y1:y2, x1:x2]  # raw crop, used for the colour estimate


def framed(img, box, margin=0.06):
    """The whole vehicle with a small margin, clipped to the image."""
    x1, y1, x2, y2 = box
    mx, my = int((x2 - x1) * margin), int((y2 - y1) * margin)
    h, w = img.shape[:2]
    return img[max(y1 - my, 0):min(y2 + my, h), max(x1 - mx, 0):min(x2 + mx, w)]


def enhance(c, target=560):
    """Enlarge to the card size, then light denoise, local contrast and sharpening."""
    s = target / max(c.shape[:2])
    if s > 1:
        c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_LANCZOS4)
    c = cv2.bilateralFilter(c, 5, 25, 5)
    l, aa, bb = cv2.split(cv2.cvtColor(c, cv2.COLOR_BGR2LAB))
    l = cv2.createCLAHE(2.0, (8, 8)).apply(l)
    c = cv2.cvtColor(cv2.merge([l, aa, bb]), cv2.COLOR_LAB2BGR)
    return cv2.addWeighted(c, 1.5, cv2.GaussianBlur(c, (0, 0), 1.5), -0.5, 0)


view = enhance(framed(img, (x1, y1, x2, y2)))


def body_colour(c, scene=None):
    """Dominant body colour as a Hebrew name. Ignores the lower third (wheels, road),
    lamp glow (saturated red), the yellow plate and glare; of the colour clusters that
    cover >= 25% of the body it takes the brightest, so dark glass does not win over
    the paint. The crop is white-balanced against the scene (grey world) first, and a dark
    body is named dark whatever its hue. Night light shifts colours: treat it as a hint.
    A body more than half covered by red lamp glow is reported as not judgeable.
    Measured on 3 night cars: 2 right + 1 honestly 'not judgeable' (before: 1 right, 2 wrong)."""
    if scene is not None:  # grey-world white balance from the whole scene (street-light cast)
        m = scene.reshape(-1, 3).astype(float)
        m = m[(m.max(1) < 245) & (m.max(1) > 20)].mean(0)
        c = np.clip(c.astype(float) * (m.mean() / m), 0, 255).astype(np.uint8)
    h = c.shape[0]
    body = c[int(h * 0.15):int(h * 0.65)]
    hsv = cv2.cvtColor(body, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
    hue, sat, val = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    glow = (sat > 60) & ((hue < 12) | (hue > 130))  # red lamp glow (magenta after balancing)
    if glow.mean() > 0.5:  # the body is lit by brake / tail lights: its own colour is hidden
        return "לא ניתן (אור בלמים)"
    plate = (hue > 15) & (hue < 35) & (sat > 90)
    hsv = hsv[~(glow | plate) & (val < 250)]
    if len(hsv) < 50:
        return "לא זוהה"
    _, lab, cen = cv2.kmeans(np.float32(hsv), 3, None,
                             (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1), 3,
                             cv2.KMEANS_PP_CENTERS)
    share = np.bincount(lab.ravel(), minlength=3) / len(lab)
    big = [i for i in range(3) if share[i] >= 0.25] or [int(share.argmax())]
    hh, s, v = cen[max(big, key=lambda i: cen[i][2])]
    if s < 90 or v < 100:  # dark paint takes the colour of the light around it: hue is unreliable
        return "לבן" if v > 175 else "כסוף / אפור" if v > 110 else "אפור כהה / שחור"
    deg = hh * 2
    for lim, name in ((15, "אדום"), (40, "כתום / חום"), (70, "צהוב / זהב"), (165, "ירוק"),
                      (260, "כחול"), (320, "סגול"), (361, "אדום")):
        if deg < lim:
            return name + (" כהה" if v < 90 else "")


def direction(text):
    """Plates, years and Latin names read left-to-right; Hebrew text right-to-left."""
    return "rtl" if any("\u0590" <= ch <= "\u05ff" for ch in text) else "ltr"


fields = {k: ("לא זוהה", "") for k in DEFAULT}
for f in a.field:
    k, rest = f.split("=", 1)
    val, _, score = rest.partition("|")
    fields[k.strip()] = (val.strip(), score.strip())
if fields["צבע"][0] == "לא זוהה":
    fields["צבע"] = (body_colour(crop, img), "הערכה")  # automatic: a hint only

card = Image.new("RGB", (W, H), (24, 26, 30))
# right half: the vehicle
pic = Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))
s = min((W // 2 - 40) / pic.width, (H - 110) / pic.height)
pic = pic.resize((int(pic.width * s), int(pic.height * s)), Image.LANCZOS)
px = W // 2 + (W // 2 - pic.width) // 2
py = 80 + (H - 100 - pic.height) // 2
card.paste(pic, (px, py))
d = ImageDraw.Draw(card)
d.rectangle([px - 2, py - 2, px + pic.width + 1, py + pic.height + 1], outline=(90, 160, 255), width=2)
d.line([W // 2, 70, W // 2, H - 20], fill=(70, 70, 80), width=2)
ft, fl, fv, fs = (ImageFont.truetype(FONT_B, 34), ImageFont.truetype(FONT_B, 24),
                  ImageFont.truetype(FONT, 26), ImageFont.truetype(FONT, 18))
d.text((W - 30, 20), a.title, font=ft, fill=(255, 255, 255), anchor="ra", direction="rtl")
# left half: data rows (right-aligned, RTL)
y, right = 95, W // 2 - 30
order = DEFAULT + [k for k in fields if k not in DEFAULT]
step = min(70, 480 // len(order))  # extra fields (speed, distance) fit in the same card
for k in order:
    val, score = fields[k]
    d.text((right, y), k + ":", font=fl, fill=(150, 190, 255), anchor="ra", direction="rtl")
    d.text((right - 130, y), val, font=fv, fill=(255, 255, 255) if val != "לא זוהה" else (140, 140, 140),
           anchor="ra", direction=direction(val))
    if score:
        col = (90, 200, 120) if score.rstrip("%").isdigit() and int(score.rstrip("%")) >= 80 else (230, 190, 80)
        d.text((30, y + 4), score, font=fs, fill=col, anchor="la")
    y += step
# confidentiality bands: "- סודי -" bold at top centre, notice at bottom centre
TOP, BOT = 56, 50
out = Image.new("RGBA", (W, H + TOP + BOT), (0, 0, 0, 0))  # top band stays transparent
out.paste(card, (0, TOP))
d = ImageDraw.Draw(out)
d.rectangle([0, H + TOP, W, H + TOP + BOT], fill=(40, 10, 12, 255))
d.text((W // 2, TOP // 2), SECRET, font=ImageFont.truetype(FONT_B, 34), fill=(255, 90, 90, 255),
       anchor="mm", direction="rtl")
d.text((W // 2, H + TOP + BOT // 2), NOTICE, font=ImageFont.truetype(FONT, 20), fill=(235, 235, 235, 255),
       anchor="mm", direction="rtl")
out.save(a.out)
print(a.out, {k: v[0] for k, v in fields.items()})
