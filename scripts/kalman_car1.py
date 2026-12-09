"""Play car1 ground-truth measurements through an OC-SORT Kalman filter."""

import argparse
from collections import deque
import csv
from pathlib import Path
import time

import cv2
import numpy as np

from nanotracker import BBox, OCSortKalmanFilter


def read_annotations(path: Path) -> dict[int, dict[str, str]]:
    """Return annotation rows keyed by one-based frame ID."""
    with path.open(newline="") as handle:
        return {int(row["frame"]): row for row in csv.DictReader(handle)}


def measurement_for_frame(
    row: dict[str, str] | None, frame_shape: tuple[int, ...]
) -> BBox | None:
    """Return a valid visible bbox, or ``None`` for a missing measurement."""
    if row is None:
        return None
    try:
        bbox = tuple(float(row[key]) for key in ("x", "y", "width", "height"))
    except (KeyError, TypeError, ValueError):
        return None
    if not np.isfinite(bbox).all() or bbox[2] <= 0 or bbox[3] <= 0:
        return None
    x, y, width, height = bbox
    frame_height, frame_width = frame_shape[:2]
    if x + width <= 0 or y + height <= 0:
        return None
    if x >= frame_width or y >= frame_height:
        return None
    return bbox


def bbox_iou(first: BBox, second: BBox) -> float:
    """Return intersection-over-union for two ``xywh`` boxes."""
    first_x, first_y, first_width, first_height = first
    second_x, second_y, second_width, second_height = second
    left = max(first_x, second_x)
    top = max(first_y, second_y)
    right = min(first_x + first_width, second_x + second_width)
    bottom = min(first_y + first_height, second_y + second_height)
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    union = first_width * first_height + second_width * second_height - intersection
    return intersection / union if union > 0 else 0.0


def bbox_corners_for_display(
    bbox: BBox, frame_shape: tuple[int, ...]
) -> tuple[tuple[int, int, int, int], bool]:
    """Clamp bbox corners for display and report whether clipping occurred."""
    x, y, width, height = bbox
    frame_height, frame_width = frame_shape[:2]
    raw = np.array((x, y, x + width, y + height), dtype=np.float64)
    clipped = np.clip(
        raw,
        (0.0, 0.0, 0.0, 0.0),
        (frame_width - 1, frame_height - 1, frame_width - 1, frame_height - 1),
    )
    return (
        (round(clipped[0]), round(clipped[1]), round(clipped[2]), round(clipped[3])),
        not np.array_equal(raw, clipped),
    )


def draw_result(
    frame: np.ndarray,
    bbox: BBox,
    *,
    frame_id: int,
    output_fps: float | None,
    iou: float | None,
    measurement_status: str,
) -> None:
    """Draw the Kalman box and frame metrics on the video frame."""
    (left, top, right, bottom), clipped = bbox_corners_for_display(
        bbox, frame.shape
    )
    prediction_only = measurement_status.startswith("missing")
    color = (0, 0, 255) if prediction_only else (255, 0, 0)
    thickness = 3 if prediction_only or clipped else 2
    cv2.rectangle(
        frame,
        (left, top),
        (right, bottom),
        color,
        thickness,
    )
    fps_text = "--" if output_fps is None else f"{output_fps:.1f}"
    iou_text = "--" if iou is None else f"{iou:.3f}"
    lines = [
        f"Frame ID: {frame_id}  |  Output FPS: {fps_text}",
        f"IoU: {iou_text}",
        f"measurement={measurement_status}",
    ]
    for index, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (20, 35 + index * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
            cv2.LINE_AA,
        )


def play(rate: str) -> None:
    """Play car1 while correcting the Kalman filter with ground truth."""
    root = Path(__file__).resolve().parents[1]
    video_path = root / "data" / f"car1_{rate}hz.mp4"
    annotation_path = root / "data" / f"car1_{rate}hz_annotations.csv"
    annotations = read_annotations(annotation_path)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    ok, frame = capture.read()
    if not ok:
        capture.release()
        raise RuntimeError(f"Could not read the first frame: {video_path}")

    measurement = measurement_for_frame(annotations.get(1), frame.shape)
    if measurement is None:
        capture.release()
        raise RuntimeError("Frame 1 must contain a valid ground-truth bbox")
    kalman = OCSortKalmanFilter(measurement)
    frame_interval = 1 / float(rate)
    next_frame_at = time.perf_counter()
    frame_id = 1
    first_frame = True
    display_times: deque[float] = deque(maxlen=13)
    try:
        while True:
            if first_frame:
                output_bbox = measurement
                iou = 1.0
                status = "initialized"
                first_frame = False
            else:
                ok, frame = capture.read()
                if not ok:
                    break
                frame_id += 1
                prediction = kalman.predict()
                measurement = measurement_for_frame(
                    annotations.get(frame_id), frame.shape
                )
                if measurement is None:
                    output_bbox = prediction
                    iou = None
                    status = "missing, predicted"
                else:
                    output_bbox = kalman.correct(measurement)
                    iou = bbox_iou(output_bbox, measurement)
                    status = "corrected"

            display_times.append(time.perf_counter())
            elapsed = display_times[-1] - display_times[0]
            output_fps = (
                (len(display_times) - 1) / elapsed if elapsed > 0 else None
            )
            draw_result(
                frame,
                output_bbox,
                frame_id=frame_id,
                output_fps=output_fps,
                iou=iou,
                measurement_status=status,
            )
            cv2.imshow("OC-SORT Kalman car1", frame)
            now = time.perf_counter()
            # Preserve source cadence while recovering from slow processing.
            next_frame_at = max(next_frame_at + frame_interval, now)
            delay_ms = max(1, round(1000 * (next_frame_at - now)))
            if cv2.waitKey(delay_ms) & 0xFF in (ord("q"), 27):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


def main() -> None:
    """Parse playback options and start the Kalman demo."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--rate", choices=("10", "30"), default="30")
    args = parser.parse_args()
    play(args.rate)


if __name__ == "__main__":
    main()
