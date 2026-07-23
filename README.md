# 🦽 BlueCore Health AI

Real-time webcam-based fall, drowsiness, and stroke-symptom monitoring for wheelchair users.

![Python](https://img.shields.io/badge/python-%3E%3D3.9-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Platform](https://img.shields.io/badge/platform-linux%20%7C%20windows%20%7C%20macos-lightgrey)
![CI](https://img.shields.io/badge/CI-GitHub%20Actions-blue)
![Status](https://img.shields.io/badge/status-active-brightgreen)

## Overview

BlueCore Health AI turns an ordinary webcam into a passive safety monitor
for wheelchair users living or working alone. It watches for three
distinct medical emergencies in parallel — a fall (with a further
escalation to a suspected loss of consciousness), sustained eye closure
suggestive of drowsiness or fainting, and facial asymmetry suggestive of
a stroke — and raises a clear on-screen alert the moment sustained
evidence crosses a validated threshold.

Each detector is grounded in an established clinical or biomechanical
signal rather than a black-box classifier: fall detection follows
shoulder-tilt and head-collapse geometry from YOLOv8 body-pose
keypoints, drowsiness detection follows the widely-used Eye Aspect
Ratio (EAR) from facial landmarks, and stroke-symptom detection follows
the facial-axis asymmetry associated with cranial nerve VII (facial
nerve) palsy — the same sign clinicians look for when checking for
one-sided facial droop. Every threshold is frame-sustained (not
single-frame), which keeps the system resistant to normal blinks,
head turns, and pose-estimation jitter.

## Features

| Feature | Detection Method | Status | Alert Level |
|---|---|---|---|
| Fall detection (lateral tilt) | YOLOv8n-pose shoulder geometry | Stable | Warning |
| Fall detection (head collapse) | YOLOv8n-pose head/shoulder ratio | Stable | Warning |
| Unconscious escalation | YOLO eye-keypoint confidence | Stable | SOS |
| Eye closure / drowsiness | MediaPipe FaceMesh EAR | Stable | Alert |
| Stroke-symptom detection | MediaPipe FaceMesh facial-axis asymmetry | Stable | Warning |
| Combined multi-detector mode | Multithreaded frame dispatch | Stable | — |

## System Architecture

```
                        Webcam/Video
                             │
                  Frame Dispatcher (main.py)
                             │
        ┌────────────────────┼────────────────────┐
        │                    │                     │
  FallDetector          EyeMonitor           StrokeDetector
  (YOLOv8-pose)         (MediaPipe)           (MediaPipe)
        │                    │                     │
        └────────────────────┼─────────────────────┘
                             │
                      Overlay Composer
                             │
                  Display / Headless Log
```

## Hardware Requirements

- **Minimum (CPU):** 4-core CPU, 8 GB RAM, Python 3.9+
- **Recommended (GPU):** NVIDIA GPU with CUDA 11.8+, 8 GB VRAM for
  real-time performance across all three detectors simultaneously

## Prerequisites & Installation

1. Ensure Python 3.9+ is installed: `python --version`
2. Clone the repository and enter it:
   ```bash
   git clone <repository-url>
   cd BlueCore-HealthAI
   ```
3. **GPU users:** install a CUDA-enabled build of PyTorch *before*
   installing the rest of the requirements (pick the command matching
   your CUDA version at https://pytorch.org/get-started/locally/):
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu118
   ```
4. Install the remaining dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   (CPU-only users can skip step 3 and just run this command — the
   CPU build of `torch` listed in `requirements.txt` will be installed
   automatically.)

## Model Weights

The `yolov8n-pose.pt` weights file is **not** committed to this
repository (see `.gitignore`). It is downloaded automatically by
Ultralytics the first time you run `--mode fall` or `--mode all`. If
your environment has no network access at runtime, download it ahead
of time from the official release page:
https://github.com/ultralytics/assets/releases and place it in the
project root (or point `config.yaml`'s `model.yolo_pose` at its path).

## Usage

```bash
# Fall detection only, forcing CPU inference
python main.py --mode fall --device cpu

# Eye-closure / drowsiness monitoring only
python main.py --mode eyes

# Stroke-symptom detection only
python main.py --mode stroke

# All three detectors at once, multithreaded
python main.py --mode all

# Headless server mode (no on-screen window), custom resolution
python main.py --mode all --no-show --resolution 640 480

# Use a video file instead of a live webcam
python main.py --mode fall --source ./assets/demo/sample.mp4
```

Each mode opens a window (unless `--no-show` is given) showing the live
feed with a colored status banner (green = stable, orange = warning,
red = alert/SOS) and, for fall detection, the YOLO pose skeleton
overlay. Press `q` in the window to quit.

## Configuration

All tunable values live in `config.yaml`:

- `camera.source` / `camera.width` / `camera.height` — input source and
  requested capture resolution.
- `device` — `"cpu"`, `"cuda:0"`, or `"cuda:1"`; used for YOLO inference.
- `model.yolo_pose` — path or name of the YOLOv8-pose weights file.
- `fall_detector.*` — tilt-angle threshold (degrees), head-drop ratio,
  fall/unconscious frame-count limits, minimum body-keypoint
  confidence, YOLO eye-confidence threshold, and the minimum shoulder
  width (in pixels) used to avoid division by a near-zero value.
- `eye_monitor.*` — EAR close threshold, sustained-closure frame limit,
  minimum eye width (pixels), the left/right eye landmark index lists,
  and MediaPipe FaceMesh confidence settings.
- `stroke_detector.*` — asymmetry threshold (degrees), sustained-frame
  buffer, the four landmark indices used for the eye and mouth axes,
  and MediaPipe FaceMesh confidence settings.

## How It Works

**FallDetector** runs YOLOv8n-pose on each frame and computes the angle
of the line between the two shoulder keypoints (`atan2(Δy, Δx)`); a
large angle indicates lateral tilt. It separately computes the ratio of
head-to-shoulder vertical distance over shoulder width; a low ratio
indicates the head has collapsed toward the shoulders. Either signal,
sustained over enough frames, raises a `WARNING: FALL` alert; if YOLO's
eye-keypoint confidence also stays low while falling, the alert
escalates to `SOS: UNCONSCIOUS`.

**EyeMonitor** runs MediaPipe FaceMesh to extract six landmarks per
eye and computes `EAR = (H1 + H2) / (2 × W)` for each eye, where H1/H2
are vertical eyelid distances and W is horizontal eye width. It uses
whichever eye is wider in the current frame (more front-on, and thus
more reliable) and raises an alert once EAR stays below threshold for
enough consecutive frames.

**StrokeDetector** also runs MediaPipe FaceMesh, computing the angle of
the eye-to-eye axis and the mouth-corner-to-mouth-corner axis. Because
a whole-head tilt rotates both axes together, only the *difference*
between them reflects genuine one-sided facial droop. A sustained
difference above threshold raises a stroke-symptom warning.

## Known Limitations

- **Lighting sensitivity** — low light degrades MediaPipe landmark
  accuracy for both eye and stroke detection.
- **Single-person only** — the system tracks only the first detected
  face/pose in frame.
- **YOLO eye confidence is a low-accuracy proxy** for actual eye
  closure; it is only used for the unconscious escalation path, never
  as the primary drowsiness signal (that's EyeMonitor's job).
- **High CPU latency** (>200ms/frame) is expected on CPU-only hardware,
  especially in `--mode all`.
- **Stroke detection may false-positive** on quick head tilts before
  the eye/mouth axes re-stabilize, or during animated speech.

## Roadmap

- Multi-person tracking and per-person alert routing
- SMS/email/push alert delivery on emergencies
- Raspberry Pi 5 port for a dedicated low-cost monitoring device
- ONNX export of all models for edge deployment
- Web-based dashboard UI for remote monitoring

## Contributing

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for
branch naming, commit conventions, and how to propose a new detector.

## License

Released under the [MIT License](LICENSE) by the BlueCore Team.
