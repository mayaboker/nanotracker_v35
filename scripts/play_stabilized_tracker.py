"""Play a video with stabilized NanoTrack and Kalman-guided search."""

import argparse
from collections import deque
import csv
import math
from pathlib import Path
import time

import cv2
import numpy as np

from nanotracker import _parameters as params
from nanotracker import BBox, NanoTrackORT, StabilizedKalmanTracker, TemplateUpdateMode, TrackingResult

_GREEN = (0, 255, 0)
_RED = (0, 0, 255)
_BLUE = (255, 0, 0)
_KALMAN_LEGEND = (
    (_GREEN, "Kalman box: corrected"),
    (_RED, "Kalman box: prediction only"),
    (_BLUE, "Outer outline of the same Kalman box"),
)


def draw_bbox_legend(frame: np.ndarray) -> None:
    """Draw a lower-left key with the box colors used by this playback."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    row_height = 24
    left = 12
    bottom = frame.shape[0] - 12
    top = bottom - row_height * len(_KALMAN_LEGEND) - 8
    width = max(cv2.getTextSize(label, font, scale, 1)[0][0] for _, label in _KALMAN_LEGEND)
    text_x = left + 36
    cv2.rectangle(frame, (left, top), (text_x + width + 8, bottom), (24, 24, 24), -1)
    for index, (color, label) in enumerate(_KALMAN_LEGEND):
        y = top + index * row_height + 21
        cv2.rectangle(frame, (left + 8, y - 12), (left + 24, y), color, 2)
        cv2.putText(frame, label, (text_x, y), font, scale, (255, 255, 255), 1, cv2.LINE_AA)


def first_annotation(path: Path) -> BBox:
    """Read the first xywh annotation from a CSV file."""
    with path.open(newline="") as handle:
        row = next(csv.DictReader(handle))
    return BBox(*(float(row[key]) for key in BBox._fields))


def draw_result(
    frame: np.ndarray,
    result: TrackingResult,
    *,
    frame_id: int,
    output_fps: float | None,
    used_estimation: bool,
) -> None:
    """Draw the filtered box, scores, and correction status on the frame."""
    x, y, width, height = result.bbox
    color = _RED if used_estimation else _GREEN
    mode = "estimation" if used_estimation else "corrected"
    top_left = (round(x), round(y))
    bottom_right = (round(x + width), round(y + height))
    cv2.rectangle(frame, top_left, bottom_right, _BLUE, 3)
    cv2.rectangle(frame, top_left, bottom_right, color, 2)
    score = result.score
    fps_text = "--" if output_fps is None else f"{output_fps:.1f}"
    lines = [
        f"Frame ID: {frame_id}  |  Output FPS: {fps_text}",
        f"success={result.success}",
        f"classifier={score.classifier_confidence:.3f}",
        f"reference={score.reference_similarity or 0.0:.3f}",
        f"template={score.template_similarity or 0.0:.3f}",
        f"combined={score.combined_score:.3f}",
        f"template_updated={score.template_updated}",
        f"mode={mode}",
    ]
    for index, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (20, 35 + index * 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )

    draw_bbox_legend(frame)


def play(
    video_path: Path,
    bbox: BBox,
    template_mode: TemplateUpdateMode,
) -> None:
    """Track from a first-frame xywh box at the video's reported frame rate."""
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"Could not read the first frame: {video_path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError(f"Could not determine the frame rate: {video_path}")

        tracker = StabilizedKalmanTracker(
            NanoTrackORT(template_update_mode=template_mode)
        )
        tracker.init(frame, bbox)
        window_name = f"Stabilized NanoTrack Kalman — {video_path.name}"
        frame_interval = 1 / fps
        next_frame_at = time.perf_counter()
        frame_id = 1
        display_times: deque[float] = deque(maxlen=13)
        while True:
            result = tracker.update(frame) if frame_id > 1 else None
            if result is not None:
                display_times.append(time.perf_counter())
                elapsed = display_times[-1] - display_times[0]
                output_fps = (
                    (len(display_times) - 1) / elapsed if elapsed > 0 else None
                )
                draw_result(
                    frame,
                    result,
                    frame_id=frame_id,
                    output_fps=output_fps,
                    used_estimation=tracker.used_estimation,
                )
            else:
                draw_bbox_legend(frame)
            cv2.imshow(window_name, frame)
            now = time.perf_counter()
            next_frame_at = max(next_frame_at + frame_interval, now)
            delay_ms = max(1, round(1000 * (next_frame_at - now)))
            if cv2.waitKey(delay_ms) & 0xFF in (ord("q"), 27):
                break
            ok, frame = capture.read()
            if not ok:
                break
            frame_id += 1
    finally:
        capture.release()
        cv2.destroyAllWindows()


def main() -> None:
    """Parse playback options and start the combined tracker."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, type=Path, help="Input movie")
    seed = parser.add_mutually_exclusive_group(required=True)
    seed.add_argument(
        "--bbox",
        type=float,
        nargs=4,
        metavar=("X", "Y", "WIDTH", "HEIGHT"),
        help="Starting box in first-frame pixels",
    )
    seed.add_argument(
        "--annotations",
        type=Path,
        help="CSV whose first row supplies the starting xywh box",
    )
    parser.add_argument(
        "--template-mode",
        type=TemplateUpdateMode,
        choices=list(TemplateUpdateMode),
        default=params.TEMPLATE_UPDATE_MODE,
    )
    args = parser.parse_args()
    try:
        bbox = (
            BBox(*args.bbox)
            if args.bbox is not None
            else first_annotation(args.annotations)
        )
    except (KeyError, StopIteration):
        parser.error("annotations need a first row with x, y, width, height")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    try:
        play(args.video, bbox, args.template_mode)
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
