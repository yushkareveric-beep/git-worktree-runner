#!/usr/bin/env python3
"""ג'רוויס בעברית: מזהה מי נמצא מול המצלמה ומקריא זאת בעברית.

הרצה ראשונה (רישום הפנים שלך, פעם אחת):   python jarvis_hebrew.py --enroll
הפעלה רגילה:                                python jarvis_hebrew.py
יציאה: מקש q או ESC בחלון המצלמה.
"""
import argparse
import asyncio
import os
import queue
import sys
import tempfile
import threading
import time
import urllib.request

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
OWNER_FILE = os.path.join(HERE, "owner.npy")
DET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
REC_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"

# ---------------------------------------------------------------- הגדרות
OWNER_NAME = "המשתמש"          # כך ייקרא הבעלים בהקראה (אפשר לשים את שמך)
VOICE = "he-IL-AvriNeural"     # קול גברי. לקול נשי: he-IL-HilaNeural
MATCH_THRESHOLD = 0.363        # סף דמיון cosine של SFace; גבוה = מחמיר יותר
STABLE_SECONDS = 1.5           # כמה זמן מצב חייב להיות יציב לפני שמקריאים
REPEAT_SECONDS = 20            # לא חוזרים על אותה הודעה לפני זמן זה
ABSENT_SECONDS = 3.0           # כמה זמן בלי פנים נחשב "לא נמצא"
CAMERA_INDEX = 0

HEB_NUMS = {1: "אחד", 2: "שני", 3: "שלושה", 4: "ארבעה", 5: "חמישה",
            6: "שישה", 7: "שבעה", 8: "שמונה", 9: "תשעה", 10: "עשרה"}


# ---------------------------------------------------------------- דיבור
class Speaker:
    """מקריא בעברית ברקע. קודם edge-tts (דורש אינטרנט), ואם אין - pyttsx3."""

    def __init__(self):
        self.q = queue.Queue()
        self.busy = False
        threading.Thread(target=self._loop, daemon=True).start()

    def say(self, text):
        print("[הקראה]", text)
        while not self.q.empty():          # הודעה חדשה דורסת הודעות ממתינות
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        self.q.put(text)

    def _loop(self):
        while True:
            text = self.q.get()
            self.busy = True
            try:
                if not self._edge(text):
                    self._local(text)
            except Exception as e:  # noqa: BLE001
                print("שגיאת הקראה:", e, file=sys.stderr)
            self.busy = False

    def _edge(self, text):
        try:
            import edge_tts
            import pygame
        except ImportError:
            return False
        path = os.path.join(tempfile.gettempdir(), "jarvis_he.mp3")
        try:
            asyncio.run(edge_tts.Communicate(text, VOICE).save(path))
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            pygame.mixer.music.load(path)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                time.sleep(0.05)
            pygame.mixer.music.unload()
            return True
        except Exception:  # אין אינטרנט וכד'
            return False

    def _local(self, text):
        import pyttsx3
        eng = pyttsx3.init()
        for v in eng.getProperty("voices"):
            blob = (v.id + " " + v.name + " " + str(getattr(v, "languages", ""))).lower()
            if "he-il" in blob or "hebrew" in blob or "asaf" in blob or "iw" in blob:
                eng.setProperty("voice", v.id)
                break
        else:
            print("לא נמצא קול עברי ב-Windows. התקן: הגדרות > זמן ושפה > דיבור > הוסף קולות > עברית",
                  file=sys.stderr)
        eng.say(text)
        eng.runAndWait()


# ---------------------------------------------------------------- זיהוי
def ensure_models():
    os.makedirs(MODELS, exist_ok=True)
    out = {}
    for name, url in (("yunet.onnx", DET_URL), ("sface.onnx", REC_URL)):
        p = os.path.join(MODELS, name)
        if not os.path.exists(p) or os.path.getsize(p) < 100_000:
            print("מוריד מודל", name, "...")
            urllib.request.urlretrieve(url, p)
        out[name] = p
    return out["yunet.onnx"], out["sface.onnx"]


class FaceEngine:
    def __init__(self):
        det, rec = ensure_models()
        self.det = cv2.FaceDetectorYN.create(det, "", (320, 320), 0.8, 0.3, 5000)
        self.rec = cv2.FaceRecognizerSF.create(rec, "")
        self.owner = np.load(OWNER_FILE) if os.path.exists(OWNER_FILE) else None

    def detect(self, frame):
        h, w = frame.shape[:2]
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(frame)
        return [] if faces is None else list(faces)

    def embed(self, frame, face):
        return self.rec.feature(self.rec.alignCrop(frame, face))

    def is_owner(self, frame, face):
        if self.owner is None:
            return False
        feat = self.embed(frame, face)
        score = max(self.rec.match(self.owner[i:i + 1], feat, cv2.FaceRecognizerSF_FR_COSINE)
                    for i in range(len(self.owner)))
        return score >= MATCH_THRESHOLD


# ---------------------------------------------------------------- מצבים
def describe(owner_present, others):
    """מחזיר (מפתח-מצב, משפט בעברית)."""
    if not owner_present and others == 0:
        return "empty", f"{OWNER_NAME} אינו נמצא מול המצלמה"
    if owner_present and others == 0:
        return "owner", f"זיהיתי את {OWNER_NAME} ליד המחשב"
    n = HEB_NUMS.get(others, str(others))
    if owner_present:
        if others == 1:
            return "owner+1", f"{OWNER_NAME} זוהה ליד המחשב, ונצפה משתתף נוסף מול המסך"
        return f"owner+{others}", f"{OWNER_NAME} זוהה ליד המחשב, ונצפו {n} משתתפים נוספים מול המסך"
    if others == 1:
        return "others1", f"{OWNER_NAME} אינו מול המצלמה, נצפה משתתף אחד מול המחשב"
    return f"others{others}", f"{OWNER_NAME} אינו מול המצלמה, נצפו {n} משתתפים מול המחשב"


class StateTracker:
    """מחליק רעשים: מקריא רק מצב יציב, ולא חוזר עליו שוב ושוב."""

    def __init__(self):
        self.cur = None
        self.since = 0.0
        self.said = None
        self.said_at = 0.0
        self.last_face = time.time()

    def update(self, owner_present, others, now):
        if owner_present or others:
            self.last_face = now
        elif now - self.last_face < ABSENT_SECONDS:
            return None                      # עדיין לא "נעלם" באמת
        key, text = describe(owner_present, others)
        if key != self.cur:
            self.cur, self.since = key, now
            return None
        if now - self.since < STABLE_SECONDS:
            return None
        if key == self.said and now - self.said_at < REPEAT_SECONDS:
            return None
        self.said, self.said_at = key, now
        return text


# ---------------------------------------------------------------- ציור
_font_cache = {}


def put_hebrew(frame, text, org, size=26, color=(0, 255, 120)):
    try:
        from bidi.algorithm import get_display
        from PIL import Image, ImageDraw, ImageFont
        if size not in _font_cache:
            for f in ("arial.ttf", "C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf"):
                try:
                    _font_cache[size] = ImageFont.truetype(f, size)
                    break
                except OSError:
                    continue
            else:
                _font_cache[size] = ImageFont.load_default()
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        ImageDraw.Draw(img).text(org, get_display(text), font=_font_cache[size],
                                 fill=(color[2], color[1], color[0]))
        frame[:] = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    except ImportError:
        pass


def corners(frame, x, y, w, h, color, t=3):
    L = max(12, min(w, h) // 4)
    for (px, py, dx, dy) in ((x, y, 1, 1), (x + w, y, -1, 1), (x, y + h, 1, -1), (x + w, y + h, -1, -1)):
        cv2.line(frame, (px, py), (px + dx * L, py), color, t)
        cv2.line(frame, (px, py), (px, py + dy * L), color, t)


# ---------------------------------------------------------------- רישום
def enroll(cap, eng):
    print("רישום: הסתכל למצלמה לבד, זז מעט. נאסוף 15 דגימות.")
    feats = []
    last = 0
    while len(feats) < 15:
        ok, frame = cap.read()
        if not ok:
            continue
        faces = eng.detect(frame)
        if len(faces) == 1 and time.time() - last > 0.4:
            feats.append(eng.embed(frame, faces[0])[0])
            last = time.time()
        for f in faces:
            x, y, w, h = map(int, f[:4])
            corners(frame, x, y, w, h, (0, 255, 120))
        put_hebrew(frame, f"רישום: {len(feats)}/15 (רק אתה בתמונה)", (10, 10))
        cv2.imshow("Jarvis", frame)
        if cv2.waitKey(1) & 0xFF in (27, ord("q")):
            return
    np.save(OWNER_FILE, np.array(feats, dtype=np.float32))
    print("נשמר:", OWNER_FILE)


# ---------------------------------------------------------------- ראשי
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enroll", action="store_true", help="רישום פני המשתמש")
    ap.add_argument("--camera", type=int, default=CAMERA_INDEX)
    ap.add_argument("--no-window", action="store_true")
    args = ap.parse_args()

    eng = FaceEngine()
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit("לא ניתן לפתוח את המצלמה")
    if args.enroll:
        enroll(cap, eng)
        return
    if eng.owner is None:
        sys.exit("לא נרשמו פנים. הרץ קודם: python jarvis_hebrew.py --enroll")

    speaker = Speaker()
    tracker = StateTracker()
    speaker.say("המערכת פועלת")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        faces = eng.detect(frame)
        owner_present, others = False, 0
        boxes = []
        # הפנים הכי תואמות לבעלים נבחרות; כל השאר "משתתפים"
        best, best_score = None, -1
        for i, f in enumerate(faces):
            feat = eng.embed(frame, f)
            score = max(eng.rec.match(eng.owner[j:j + 1], feat, cv2.FaceRecognizerSF_FR_COSINE)
                        for j in range(len(eng.owner)))
            if score >= MATCH_THRESHOLD and score > best_score:
                best, best_score = i, score
        for i, f in enumerate(faces):
            is_o = i == best
            owner_present |= is_o
            others += 0 if is_o else 1
            boxes.append((tuple(map(int, f[:4])), is_o))

        text = tracker.update(owner_present, others, time.time())
        if text:
            speaker.say(text)

        if not args.no_window:
            for (x, y, w, h), is_o in boxes:
                col = (0, 255, 120) if is_o else (0, 165, 255)
                corners(frame, x, y, w, h, col)
                put_hebrew(frame, OWNER_NAME if is_o else "משתתף", (x, max(0, y - 32)), 22, col)
            put_hebrew(frame, describe(owner_present, others)[1], (10, 10), 24)
            cv2.imshow("Jarvis", frame)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
