"""Downloads the MediaPipe Tasks model files needed by main.py."""
import os
import urllib.request

MODELS_DIR = "models"
MODELS = {
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    ),
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    ),
}

os.makedirs(MODELS_DIR, exist_ok=True)

for filename, url in MODELS.items():
    dest = os.path.join(MODELS_DIR, filename)
    if os.path.exists(dest):
        print(f"  [skip] {filename} already exists")
        continue
    print(f"  Downloading {filename} ...", end=" ", flush=True)
    urllib.request.urlretrieve(url, dest)
    print(f"done ({os.path.getsize(dest) // 1024} KB)")

print("Models ready.")