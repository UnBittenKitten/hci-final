"""
Gesture detection helpers for the MediaPipe Tasks API.

All functions receive plain lists of NormalizedLandmark objects
(e.g. face_result.face_landmarks[0] or hand_result.hand_landmarks[0]).

Blendshape helpers receive the list returned by
face_result.face_blendshapes[0].
"""


# ── face expressions (blendshape-based) ──────────────────────────────────────

def get_blendshape(blendshapes, name: str) -> float:
    for bs in blendshapes:
        if bs.category_name == name:
            return bs.score
    return 0.0


def get_smile_score(blendshapes) -> float:
    """Average of left + right smile scores (0–1)."""
    left  = get_blendshape(blendshapes, "mouthSmileLeft")
    right = get_blendshape(blendshapes, "mouthSmileRight")
    return (left + right) / 2.0


# ── hand gestures (landmark-based) ───────────────────────────────────────────

def _up(lm, tip: int, pip: int) -> bool:
    """True when finger tip is higher on screen (smaller y) than its PIP joint."""
    return lm[tip].y < lm[pip].y


def is_thumbs_up(landmarks) -> bool:
    lm = landmarks

    # Thumb extended upward: tip → IP → MCP decreasing y
    thumb_up = lm[4].y < lm[3].y < lm[2].y

    # All four fingers folded (tip below PIP)
    fingers_folded = (
        lm[8].y  > lm[6].y  and
        lm[12].y > lm[10].y and
        lm[16].y > lm[14].y and
        lm[20].y > lm[18].y
    )

    return thumb_up and fingers_folded


def is_open_palm(landmarks) -> bool:
    """All four fingers and thumb clearly extended."""
    lm = landmarks
    return (
        _up(lm, 8,  6)  and   # index
        _up(lm, 12, 10) and   # middle
        _up(lm, 16, 14) and   # ring
        _up(lm, 20, 18)       # pinky
    )


def is_both_palms_open(hand_landmarks_list) -> bool:
    """True when exactly two hands are detected and both are open palms."""
    return (
        len(hand_landmarks_list) == 2
        and is_open_palm(hand_landmarks_list[0])
        and is_open_palm(hand_landmarks_list[1])
    )


def is_peace_sign(landmarks) -> bool:
    lm = landmarks

    index_up     = _up(lm, 8,  6)
    middle_up    = _up(lm, 12, 10)
    ring_folded  = lm[16].y > lm[14].y
    pinky_folded = lm[20].y > lm[18].y

    # Thumb position is not checked — it can be tucked or sideways and still
    # look like a peace sign; checking it causes constant false resets.
    return index_up and middle_up and ring_folded and pinky_folded