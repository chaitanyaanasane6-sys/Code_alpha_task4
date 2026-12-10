# Object Detection and Tracking (Task 4)

Real-time **object detection** with **YOLOv8** and multi-object **tracking**
with **SORT**, implemented on top of OpenCV.

This project fulfils **Task 4** of the internship assignment:

> ● Set up real-time video input using a webcam or video file (OpenCV).
> ● Use a pre-trained model like YOLO or Faster R-CNN for object detection.
> ● Process each video frame to detect objects and draw bounding boxes.
> ● Apply object tracking using algorithms like SORT or Deep SORT.
> ● Display the output with labels and tracking IDs in real time.

---

## Project structure

```
object_detection_tracking/
├── detect_and_track.py      # Main script: detection + tracking + display
├── sort/
│   ├── __init__.py          # Package export
│   └── sort.py              # SORT tracker implementation (Kalman + IoU)
├── requirements.txt         # Python dependencies
├── README.md                # This file
├── output/                  # Annotated videos are written here (optional)
└── models/                  # (optional) cached YOLOv8 weights
```

---

## How it works

1. **Video input** — OpenCV `VideoCapture` opens either a webcam index
   (`0`, `1`, …) or a video file path (`video.mp4`).
2. **Detection** — each frame is passed to a pre-trained **YOLOv8** model
   from Ultralytics. The model returns bounding boxes, confidence scores
   and COCO class ids for up to 80 object categories.
3. **Drawing** — detected boxes are drawn on the frame together with the
   class label (e.g. `person`, `car`) and the confidence score.
4. **Tracking** — the detections are fed to **SORT** (Simple Online Realtime
   Tracker), which assigns a persistent numeric **tracking id** to each
   object so it can be followed across frames.
5. **Display** — the annotated frame is shown live in an OpenCV window,
   with labels, tracking ids, an FPS counter and a per-class count overlay.

### Why SORT?

SORT is a classic, lightweight multiple-object tracker. It models each
object as a constant-velocity **Kalman filter** and associates detections
across frames using the **IoU** (Intersection-over-Union) between predicted
and measured boxes. The Hungarian algorithm (via `scipy`) finds the
optimal assignment. It is fast, dependency-light and well suited to
real-time video.

---

## Installation

### 1. Create a virtual environment (recommended)

```bash
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

This installs `ultralytics` (YOLOv8 + PyTorch), `opencv-python`,
`numpy`, `scipy` and `filterpy`.

### 3. (Optional) GPU support

`ultralytics` installs a CPU build of PyTorch by default. For GPU
acceleration follow the official PyTorch guide:
<https://pytorch.org/get-started/locally/>

---

## Usage

All commands below are run from the project root
(`object_detection_tracking/`).

### Run on the default webcam

```bash
python detect_and_track.py
```

### Run on a video file

```bash
python detect_and_track.py --source path/to/video.mp4
```

### Use a larger / more accurate model

```bash
python detect_and_track.py --weights yolov8s.pt    # small
python detect_and_track.py --weights yolov8m.pt    # medium
python detect_and_track.py --weights yolov8l.pt    # large
```

The first time you run a model, the weights are downloaded automatically
to the current directory.

### Filter to specific classes

Only show persons and cars (COCO ids `0` and `2`):

```bash
python detect_and_track.py --classes 0 2
```

### Save the annotated output

```bash
python detect_and_track.py --source video.mp4 --output output/run.mp4
```

### Run headless (no GUI window, e.g. on a server)

```bash
python detect_and_track.py --source video.mp4 --output output/run.mp4 --no-display
```

---

## Command-line options

| Option         | Default     | Description                                                        |
| -------------- | ----------- | ------------------------------------------------------------------ |
| `--source`     | `0`         | Video source: a webcam index (`0`, `1`, …) or a video file path.   |
| `--weights`    | `yolov8n.pt`| YOLOv8 weights file (`yolov8n/s/m/l/x`).                           |
| `--conf`       | `0.35`      | Minimum detection confidence to keep.                             |
| `--iou`        | `0.5`       | Non-Maximum-Suppression IoU threshold inside YOLOv8.               |
| `--classes`    | all         | Optional list of COCO class ids to keep (e.g. `0 2`).              |
| `--output`     | none        | Optional output video file for annotated frames.                   |
| `--max-age`    | `30`        | SORT: frames a track survives without an update before deletion.   |
| `--min-hits`   | `3`         | SORT: consecutive hits needed to start reporting a track.          |
| `--no-display` | off         | Do not open a GUI window (useful on headless servers).             |

### Keyboard shortcuts (when the GUI window is open)

| Key | Action                              |
| --- | ----------------------------------- |
| `q` | Quit.                               |
| `s` | Toggle the on-screen stats overlay. |

---

## On-screen overlay

The top-left of the annotated frame shows:

- **FPS** — measured processing rate.
- **Active tracks** — number of objects currently being tracked.
- A per-class breakdown (e.g. `person: 3`, `car: 2`).

Each tracked object is drawn with:

- A coloured **bounding box** (stable colour per tracking id).
- A **label** of the form `class_name #id`, e.g. `person #7`.

---

## COCO classes

YOLOv8 (the default `yolov8n.pt`) is trained on the COCO dataset, which
contains 80 object categories, including:

`person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`, `traffic light`,
`fire hydrant`, `stop sign`, `bird`, `cat`, `dog`, `horse`, `chair`,
`couch`, `potted plant`, `bed`, `dining table`, `tv`, `laptop`, `cell
phone`, `book`, `clock`, `vase`, `scissors`, `teddy bear`, …

---

## Troubleshooting

| Problem                                   | Fix                                                                 |
| ----------------------------------------- | ------------------------------------------------------------------- |
| `Could not open video source`             | Check the camera index or the file path. On Linux, make sure the user is in the `video` group. |
| Webcam shows a black frame                | Try `--source 1`, or close other apps using the camera.             |
| Low FPS                                   | Use the smaller `yolov8n.pt` model, lower the input resolution, or run on a GPU. |
| `ModuleNotFoundError: No module named 'ultralytics'` | `pip install -r requirements.txt`.                        |
| Chinese / non-ASCII text missing in overlay | The overlay only uses ASCII labels by design.                       |

---

## References

1. Bewley, A., Ge, Z., Ott, L., Ramos, F. & Upcroft, B. (2016). *Simple
   Online and Realtime Tracking*. ICIP 2016. — the original SORT paper.
2. Jocher, G. et al. (2023). *Ultralytics YOLOv8*. <https://github.com/ultralytics/ultralytics>
3. Bradski, G. (2000). *The OpenCV Library*. Dr. Dobb's Journal.

---

## Author

Internship deliverable — Task 4: Object Detection and Tracking.
