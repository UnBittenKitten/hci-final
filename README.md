# Gesture Image Viewer

A real-time gesture-controlled image viewer built with Python, MediaPipe, and OpenCV. Hold a hand gesture (or smile) in front of your webcam for ~1 second to display the corresponding image in full screen.

## Gestures

| Gesture | How to perform | Image shown |
|---|---|---|
| Smile | Smile naturally at the camera | `images/image1.*` |
| Both Palms Open | Raise both open hands toward the camera | `images/image2.*` |
| Thumbs Up | Fist with thumb extended upward | `images/image3.*` |
| Peace Sign | Index and middle fingers extended in a V | `images/image4.*` |

## Setup

Requires Python 3.9+.

```bat
setup.bat
```

This creates a `.venv`, installs all dependencies, and downloads the two MediaPipe model files (~11 MB total).

Then place your images in the `images/` folder:

```
images/image1.*   ← shown on Smile
images/image2.*   ← shown on Both Palms Open
images/image3.*   ← shown on Thumbs Up
images/image4.*   ← shown on Peace Sign
```

Supported formats: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`

If an image file is missing, a solid-color placeholder is shown so gesture detection can still be tested.

## Running

```bat
run.bat
```

## Controls

| Key | Action |
|---|---|
| `Q` | Quit the application |
| `R` | Return to detection mode (from any state) |

## Project structure

```
hci-final/
├── main.py              # main loop, UI, state machine
├── gestures.py          # gesture detection functions
├── download_models.py   # downloads MediaPipe model files
├── requirements.txt     # Python dependencies
├── setup.bat            # one-time setup script
├── run.bat              # launch script
├── models/
│   ├── face_landmarker.task   # facial mesh + blendshapes model (~3.6 MB)
│   └── hand_landmarker.task   # hand landmark model (~7.6 MB)
└── images/
    ├── image1.*
    ├── image2.*
    ├── image3.*
    └── image4.*
```

## Dependencies

| Package | Purpose |
|---|---|
| `mediapipe >= 0.10.0` | Face and hand landmark inference |
| `opencv-python >= 4.8.0` | Webcam capture, image I/O, drawing |
| `numpy >= 1.23.0` | Frame buffer manipulation |

## How it works

The app runs a `while True` loop with three states:

- **`detecting`** — reads webcam frames, runs both detectors, waits for a gesture.
- **`confirming`** — counts consecutive frames with the same gesture. After 25 frames (~1 s at 25 fps) it loads the image and transitions to `showing`. Any frame without the gesture resets back to `detecting`.
- **`showing`** — displays the loaded image until `R` is pressed.

The webcam frame is mirrored horizontally (`cv2.flip`) before processing so the display works like a mirror.

Gesture detection priority (highest to lowest): Both Palms Open → Thumbs Up → Peace Sign → Smile.

Smile detection uses MediaPipe blendshape scores (`mouthSmileLeft` + `mouthSmileRight`, threshold 0.40). Hand gestures use the 21 normalized landmarks per hand, comparing fingertip `y` coordinates against PIP joint `y` coordinates.