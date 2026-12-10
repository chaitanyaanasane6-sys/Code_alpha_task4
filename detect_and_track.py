"""
Real-time Object Detection and Tracking
=======================================

Task 4 — Internship deliverable
-------------------------------
This script performs real-time object detection and multi-object tracking
on a video stream (either a webcam or a video file).

Pipeline
--------
1. Open a video source with OpenCV (default webcam, index 0).
2. Run a pre-trained YOLOv8 model on every frame (Ultralytics).
3. Draw bounding boxes around detected objects with their class label and
   confidence score.
4. Feed the detections to a SORT tracker which assigns a persistent
   numeric tracking ID to each object.
5. Display the annotated frame in real time with labels and IDs.

Usage
-----
Run from the project root (after installing the requirements):

    # 1) Default webcam (camera index 0)
    python detect_and_track.py

    # 2) A specific video file
    python detect_and_track.py --source path/to/video.mp4

    # 3) A different camera index
    python detect_and_track.py --source 1

    # 4) Use a custom YOLOv8 model and confidence threshold
    python detect_and_track.py --weights yolov8s.pt --conf 0.5

    # 5) Save the annotated output to a file as well
    python detect_and_track.py --source video.mp4 --output output/run.mp4

Notes
-----
* The first run downloads the YOLOv8 weights from the Ultralytics CDN and
  caches them in the working directory.
* Press `q` to quit, `s` to toggle the on-screen statistics overlay.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import defaultdict
from typing import List, Tuple

import cv2
import numpy as np

# Local SORT tracker implementation.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sort import Sort

try:
    from ultralytics import YOLO
except ImportError:  # pragma: no cover - graceful failure message
    YOLO = None
    print(
        "[ERROR] The `ultralytics` package is required for YOLOv8 detection.\n"
        "        Install it with:  pip install ultralytics"
    )


# ----------------------------------------------------------------------------
# Argument parsing
# ----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time object detection (YOLOv8) and tracking (SORT)."
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help=(
            "Video source: a camera index (e.g. 0, 1) or a path to a video "
            "file. Default: 0 (default webcam)."
        ),
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="yolov8n.pt",
        help=(
            "Path to a YOLOv8 weights file (e.g. yolov8n.pt, yolov8s.pt, "
            "yolov8m.pt). If the file is missing it is downloaded."
        ),
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Minimum detection confidence to keep. Default: 0.35.",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.5,
        help="NMS IoU threshold inside YOLOv8. Default: 0.5.",
    )
    parser.add_argument(
        "--classes",
        type=int,
        nargs="*",
        default=None,
        help=(
            "Optional list of COCO class ids to keep (e.g. 0 2 for person "
            "and car). If omitted, all classes are detected."
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            "Optional output video file to write annotated frames to "
            "(e.g. output/run.mp4)."
        ),
    )
    parser.add_argument(
        "--max-age",
        type=int,
        default=30,
        help="SORT `max_age`: frames a track survives without an update.",
    )
    parser.add_argument(
        "--min-hits",
        type=int,
        default=3,
        help="SORT `min_hits`: consecutive hits needed to report a track.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Do not open a GUI window (useful on headless servers).",
    )
    return parser.parse_args()


# ----------------------------------------------------------------------------
# Colour helpers
# ----------------------------------------------------------------------------
_COLOURS = [
    (255, 56, 56),
    (56, 255, 56),
    (56, 56, 255),
    (255, 165, 0),
    (0, 255, 255),
    (255, 0, 255),
    (128, 0, 128),
    (0, 128, 128),
    (128, 128, 0),
    (255, 192, 203),
    (0, 191, 255),
    (50, 205, 50),
    (220, 20, 60),
    (255, 215, 0),
]


def _colour_for(track_id: int) -> Tuple[int, int, int]:
    """Stable colour per track id for easier visual following."""
    return _COLOURS[track_id % len(_COLOURS)]


# ----------------------------------------------------------------------------
# Detection + drawing helpers
# ----------------------------------------------------------------------------
COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]


def class_name(cls_id: int) -> str:
    """Return the COCO class name for a numeric id, or a fallback string."""
    if 0 <= cls_id < len(COCO_NAMES):
        return COCO_NAMES[cls_id]
    return f"class_{cls_id}"


def draw_tracks(
    frame: np.ndarray,
    tracks: np.ndarray,
    show_stats: bool = True,
    fps: float = 0.0,
) -> Tuple[np.ndarray, int]:
    """Draw bounding boxes, labels and tracking IDs on the frame.

    Returns the annotated frame and the number of tracks drawn.
    """
    count = 0
    per_class: dict = defaultdict(int)

    if tracks is not None and len(tracks) > 0:
        for t in tracks:
            x1, y1, x2, y2 = t[:4]
            track_id = int(t[4])
            cls_id = int(t[5])
            # Coordinates must be valid image pixels.
            h, w = frame.shape[:2]
            x1 = max(0, int(round(x1)))
            y1 = max(0, int(round(y1)))
            x2 = min(w, int(round(x2)))
            y2 = min(h, int(round(y2)))
            if x2 <= x1 or y2 <= y1:
                continue

            colour = _colour_for(track_id)
            label = f"{class_name(cls_id)} #{track_id}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)

            # Filled label background.
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            y_label = max(0, y1 - th - 8)
            cv2.rectangle(
                frame,
                (x1, y_label),
                (x1 + tw + 6, y_label + th + 6),
                colour,
                -1,
            )
            cv2.putText(
                frame,
                label,
                (x1 + 3, y_label + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            per_class[cls_id] += 1
            count += 1

    if show_stats:
        _draw_stats(frame, fps, count, per_class)

    return frame, count


def _draw_stats(
    frame: np.ndarray,
    fps: float,
    track_count: int,
    per_class: dict,
) -> None:
    """Draw a small semi-transparent statistics panel in the top-left."""
    overlay = frame.copy()
    h, w = frame.shape[:2]
    panel_w = min(280, w - 10)
    panel_h = 70 + 22 * len(per_class)
    cv2.rectangle(overlay, (8, 8), (8 + panel_w, 8 + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

    cv2.putText(
        frame,
        f"FPS: {fps:5.1f}",
        (16, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Active tracks: {track_count}",
        (16, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    y = 78
    for cls_id, n in sorted(per_class.items()):
        cv2.putText(
            frame,
            f"{class_name(cls_id)}: {n}",
            (16, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (200, 255, 200),
            1,
            cv2.LINE_AA,
        )
        y += 22


def open_source(source: str):
    """Open a webcam index or a video file and return a VideoCapture."""
    # A purely numeric string -> camera index.
    if source.isdigit():
        return cv2.VideoCapture(int(source))
    return cv2.VideoCapture(source)


def resolve_source(source: str):
    """Return a (cv2.VideoCapture, source_description) pair."""
    if source.isdigit():
        cap = cv2.VideoCapture(int(source))
        desc = f"webcam #{source}"
    else:
        cap = cv2.VideoCapture(source)
        desc = f"video file '{source}'"
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {desc}")
    return cap, desc


def build_writer(output_path: str, cap, fourcc="mp4v"):
    """Build a VideoWriter whose resolution/fps match the capture."""
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    codec = cv2.VideoWriter_fourcc(*fourcc)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    return cv2.VideoWriter(output_path, codec, fps, (w, h))


# ----------------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------------
def run(args: argparse.Namespace) -> int:
    if YOLO is None:
        return 1

    # Load the YOLOv8 model (downloads weights on first use).
    print(f"[INFO] Loading YOLOv8 model: {args.weights}")
    model = YOLO(args.weights)
    print("[INFO] Model loaded.")

    cap, source_desc = resolve_source(args.source)
    print(f"[INFO] Opened video source: {source_desc}")

    writer = None
    if args.output:
        writer = build_writer(args.output, cap)
        print(f"[INFO] Writing annotated output to: {args.output}")

    # Instantiate the SORT tracker.
    tracker = Sort(
        max_age=args.max_age,
        min_hits=args.min_hits,
        iou_threshold=args.iou,
    )

    win_name = "Object Detection & Tracking (YOLOv8 + SORT)"
    if not args.no_display:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    show_stats = True
    frame_index = 0
    fps = 0.0
    fps_timer = time.time()
    fps_frames = 0

    print("[INFO] Running. Press 'q' to quit, 's' to toggle stats overlay.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[INFO] End of stream or failed grab.")
                break
            frame_index += 1

            # ----- Detection -------------------------------------------------
            results = model(
                frame,
                conf=args.conf,
                iou=args.iou,
                classes=args.classes,
                verbose=False,
            )[0]

            detections: List[List[float]] = []
            if results.boxes is not None and len(results.boxes) > 0:
                boxes = results.boxes.xyxy.cpu().numpy()
                confs = results.boxes.conf.cpu().numpy()
                cls_ids = results.boxes.cls.cpu().numpy().astype(int)
                for box, conf, cls_id in zip(boxes, confs, cls_ids):
                    x1, y1, x2, y2 = box.tolist()
                    detections.append(
                        [x1, y1, x2, y2, float(conf), int(cls_id)]
                    )

            dets_np = (
                np.array(detections, dtype=np.float32)
                if detections
                else np.empty((0, 6), dtype=np.float32)
            )

            # ----- Tracking --------------------------------------------------
            tracks = tracker.update(dets_np)

            # ----- Drawing ---------------------------------------------------
            annotated, track_count = draw_tracks(
                frame, tracks, show_stats=show_stats, fps=fps
            )

            if writer is not None:
                writer.write(annotated)

            if not args.no_display:
                cv2.imshow(win_name, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    print("[INFO] Quit requested by user.")
                    break
                if key == ord("s"):
                    show_stats = not show_stats
                    print(f"[INFO] Stats overlay: {'on' if show_stats else 'off'}.")

            # ----- FPS estimation -------------------------------------------
            fps_frames += 1
            now = time.time()
            if now - fps_timer >= 1.0:
                fps = fps_frames / (now - fps_timer)
                fps_timer = now
                fps_frames = 0
                print(
                    f"[INFO] frame {frame_index:5d} | "
                    f"fps {fps:5.1f} | tracks {track_count}"
                )
    except KeyboardInterrupt:
        print("[INFO] Interrupted by user (Ctrl-C).")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        print("[INFO] Done.")

    return 0


if __name__ == "__main__":
    sys.exit(run(parse_args()))
