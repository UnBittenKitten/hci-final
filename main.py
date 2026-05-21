"""
Gesture-triggered video player — MediaPipe Tasks API edition
-------------------------------------------------------------
Hold a gesture for ~1 second to trigger its video.

Gestures  →  images (put your images in the images/ folder):
  Smile       →  images/image1.jpg  (or .png)
  Both Palms  →  images/image2.jpg
  Thumbs Up   →  images/image3.jpg
  Peace Sign  →  images/image4.jpg

Controls:
  Q  – quit at any time
  R  – cancel / skip back to detection
"""

import os, sys
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from gestures import get_smile_score, is_thumbs_up, is_peace_sign, is_both_palms_open

# ── thresholds ────────────────────────────────────────────────────────────────

SMILE_THRESHOLD        = 0.40   # blendshape score 0-1
GESTURE_CONFIRM_FRAMES = 25     # hold frames before triggering (~1 s @ 25 fps)

# ── video mapping ─────────────────────────────────────────────────────────────

def _img_path(n):
    for ext in ("jpg", "jpeg", "png", "bmp", "webp"):
        p = os.path.join("images", f"image{n}.{ext}")
        if os.path.exists(p):
            return p
    return os.path.join("images", f"image{n}.jpg")   # fallback (missing)

GESTURE_IMAGES = {
    "smile":      _img_path(1),
    "both_palms": _img_path(2),
    "thumbs_up":  _img_path(3),
    "peace_sign": _img_path(4),
}
GESTURE_LABELS = {
    "smile":       "Smile  :)",
    "both_palms":  "Both Palms Open",
    "thumbs_up":   "Thumbs Up",
    "peace_sign":  "Peace Sign",
}

HINTS = [
    "Smile           → video 1",
    "Both Palms   → video 2",
    "Thumbs Up  → video 3",
    "Peace Sign  → video 4",
]

# ── colours ───────────────────────────────────────────────────────────────────

GREEN = (0, 220, 0)
GREY  = (140, 140, 140)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


# ── UI helpers ────────────────────────────────────────────────────────────────

def put(img, text, pos, scale=0.75, thick=2, fg=WHITE, bg=BLACK):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), bl = cv2.getTextSize(text, font, scale, thick)
    x, y = pos
    cv2.rectangle(img, (x - 3, y - th - 3), (x + tw + 3, y + bl + 1), bg, -1)
    cv2.putText(img, text, (x, y), font, scale, fg, thick, cv2.LINE_AA)


def draw_hand(img, landmarks, w, h):
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    connections = [
        (0,1),(1,2),(2,3),(3,4),
        (0,5),(5,6),(6,7),(7,8),
        (5,9),(9,10),(10,11),(11,12),
        (9,13),(13,14),(14,15),(15,16),
        (13,17),(0,17),(17,18),(18,19),(19,20),
    ]
    for a, b in connections:
        cv2.line(img, pts[a], pts[b], (0, 200, 200), 2)
    for p in pts:
        cv2.circle(img, p, 4, (255, 255, 0), -1)


def draw_face_contour(img, landmarks, w, h):
    CONTOUR = [
        10,338,297,332,284,251,389,356,454,323,361,288,
        397,365,379,378,400,377,152,148,176,149,150,136,
        172,58,132,93,234,127,162,21,54,103,67,109,10
    ]
    pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in CONTOUR]
    for i in range(len(pts) - 1):
        cv2.line(img, pts[i], pts[i+1], (180, 120, 255), 1)


def draw_progress_bar(img, progress, label):
    h, w = img.shape[:2]
    bw = int(w * 0.55)
    bx = w // 2 - bw // 2
    by = h - 48
    bh = 18
    filled = int(bw * min(progress, 1.0))
    cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (50, 50, 50), -1)
    cv2.rectangle(img, (bx, by), (bx + filled, by + bh), GREEN, -1)
    cv2.rectangle(img, (bx, by), (bx + bw, by + bh), GREY, 1)
    put(img, f"Hold: {label}", (bx, by - 6), scale=0.55, thick=1)


def placeholder_frame(gesture, shape):
    h, w = shape[:2]
    colours = {
        "smile":      (0, 150, 0),
        "both_palms": (0, 0, 150),
        "thumbs_up":  (150, 80, 0),
        "peace_sign": (100, 0, 150),
    }
    frame = np.full((h, w, 3), colours.get(gesture, (60, 60, 60)), dtype=np.uint8)
    put(frame, f"[No image found]  gesture: {GESTURE_LABELS.get(gesture, gesture)}",
        (20, h // 2), scale=0.85, thick=2)
    put(frame, "Press R to return to detection",
        (20, h // 2 + 44), scale=0.6, thick=1)
    return frame


# ── model loading ─────────────────────────────────────────────────────────────

def load_detectors():
    face_path = os.path.join("models", "face_landmarker.task")
    hand_path = os.path.join("models", "hand_landmarker.task")

    for p in (face_path, hand_path):
        if not os.path.exists(p):
            sys.exit(
                f"ERROR: model file not found: {p}\n"
                "Run:  .venv\\Scripts\\python download_models.py"
            )

    face_opts = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=face_path),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=True,
        min_face_detection_confidence=0.5,
    )
    hand_opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=hand_path),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5,
    )
    return (
        mp_vision.FaceLandmarker.create_from_options(face_opts),
        mp_vision.HandLandmarker.create_from_options(hand_opts),
    )


# ── gesture detection ─────────────────────────────────────────────────────────

def detect_gesture(face_result, hand_result) -> str | None:
    # Two-hand gesture checked first (most specific)
    if is_both_palms_open(hand_result.hand_landmarks):
        return "both_palms"

    # Single-hand gestures
    for lms in hand_result.hand_landmarks:
        if is_thumbs_up(lms):
            return "thumbs_up"
        if is_peace_sign(lms):
            return "peace_sign"

    # Face expression
    if face_result.face_blendshapes:
        bs = face_result.face_blendshapes[0]
        if get_smile_score(bs) > SMILE_THRESHOLD:
            return "smile"

    return None


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    face_detector, hand_detector = load_detectors()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("ERROR: cannot open webcam.")

    state           = "detecting"
    pending_gesture = None
    confirm_count   = 0
    active_gesture  = None
    display_image   = None   # np array shown while in "showing" state

    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

        # ── SHOWING IMAGE ─────────────────────────────────────────────────────
        if state == "showing":
            if key == ord("r"):
                state = "detecting"
                display_image = None
                continue
            cv2.imshow("Gesture Video Player", display_image)
            continue

        # ── DETECTING / CONFIRMING ────────────────────────────────────────────
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        face_result = face_detector.detect(mp_img)
        hand_result = hand_detector.detect(mp_img)

        # Draw overlays
        if face_result.face_landmarks:
            draw_face_contour(frame, face_result.face_landmarks[0], w, h)
        for hand_lms in hand_result.hand_landmarks:
            draw_hand(frame, hand_lms, w, h)

        current_gesture = detect_gesture(face_result, hand_result)

        # State machine
        if state == "detecting":
            if current_gesture:
                pending_gesture = current_gesture
                confirm_count   = 1
                state           = "confirming"

        elif state == "confirming":
            if current_gesture == pending_gesture:
                confirm_count += 1
                if confirm_count >= GESTURE_CONFIRM_FRAMES:
                    active_gesture = pending_gesture
                    ipath = GESTURE_IMAGES.get(pending_gesture, "")
                    img = cv2.imread(ipath) if os.path.exists(ipath) else None
                    if img is not None:
                        # Resize to match webcam frame size so the window doesn't jump
                        display_image = cv2.resize(img, (w, h))
                    else:
                        print(f"[warn] not found: {ipath!r} — showing placeholder")
                        ret2, cam2 = cap.read()
                        display_image = placeholder_frame(
                            active_gesture, cam2.shape if ret2 else frame.shape
                        )
                    state           = "showing"
                    pending_gesture = None
                    confirm_count   = 0
            else:
                state           = "detecting"
                pending_gesture = None
                confirm_count   = 0

        # HUD
        if current_gesture:
            put(frame, f"Gesture: {GESTURE_LABELS[current_gesture]}",
                (10, 36), scale=0.85, thick=2, fg=GREEN)
        else:
            put(frame, "No gesture", (10, 36), scale=0.7, thick=1, fg=GREY)

        for i, line in enumerate(HINTS):
            put(frame, line, (w - 230, 30 + i * 26), scale=0.48, thick=1)

        put(frame, "Q quit   R reset", (10, h - 10), scale=0.48, thick=1, fg=GREY)

        if state == "confirming":
            draw_progress_bar(frame, confirm_count / GESTURE_CONFIRM_FRAMES,
                              GESTURE_LABELS.get(pending_gesture, ""))

        cv2.imshow("Gesture Video Player", frame)

    cap.release()
    cv2.destroyAllWindows()
    face_detector.close()
    hand_detector.close()


if __name__ == "__main__":
    main()
