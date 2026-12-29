"""Play car1 with NanoTrack bounding boxes and appearance scores."""

import argparse
from collections import deque
import csv
from pathlib import Path
import time

import cv2
import numpy as np

from nanotracker import _parameters as params
from nanotracker import BBox, NanoTrackORT, TemplateUpdateMode, TrackingResult


_GREEN = (0, 255, 0)
_RED = (0, 0, 255)
_BLUE = (255, 0, 0)
_PLAIN_LEGEND = ((_GREEN, "Accepted visual result"), (_RED, "Rejected visual result"))
_KALMAN_LEGEND = (
    (_GREEN, "Kalman box: corrected"),
    (_RED, "Kalman box: prediction only"),
    (_BLUE, "Outer outline of the same Kalman box"),
)


def draw_bbox_legend(frame: np.ndarray, *, stabilized: bool) -> None:
    """Draw a lower-left key with the box colors used by this playback."""
    entries = _KALMAN_LEGEND if stabilized else _PLAIN_LEGEND
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    row_height = 24
    left = 12
    bottom = frame.shape[0] - 12
    top = bottom - row_height * len(entries) - 8
    width = max(cv2.getTextSize(label, font, scale, 1)[0][0] for _, label in entries)
    text_x = left + 36
    cv2.rectangle(frame, (left, top), (text_x + width + 8, bottom), (24, 24, 24), -1)
    for index, (color, label) in enumerate(entries):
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
    display_success: bool | None = None,
    mode: str | None = None,
    tracker_bbox: BBox | None = None,
) -> None:
    """Draw the tracking result, source frame ID, and playback rate."""
    x, y, width, height = result.bbox
    visible_success = result.success if display_success is None else display_success
    color = _GREEN if visible_success else _RED
    if tracker_bbox is not None:
        tracker_x, tracker_y, tracker_width, tracker_height = tracker_bbox
        cv2.rectangle(
            frame,
            (round(tracker_x), round(tracker_y)),
            (round(tracker_x + tracker_width), round(tracker_y + tracker_height)),
            _BLUE,
            3,
        )
    cv2.rectangle(
        frame,
        (round(x), round(y)),
        (round(x + width), round(y + height)),
        color,
        2,
    )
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
    ]
    if mode is not None:
        lines.append(f"mode={mode}")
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

    draw_bbox_legend(frame, stabilized=tracker_bbox is not None)


def play(rate: str, template_mode: TemplateUpdateMode) -> None:
    """Play one car1 video with live tracking annotations."""
    root = Path(__file__).resolve().parents[1]
    video_path = root / "data" / f"car1_{rate}hz.mp4"
    annotation_path = root / "data" / f"car1_{rate}hz_annotations.csv"
    bbox = first_annotation(annotation_path)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    ok, frame = capture.read()
    if not ok:
        capture.release()
        raise RuntimeError(f"Could not read the first frame: {video_path}")

    tracker = NanoTrackORT(template_update_mode=template_mode)
    tracker.init(frame, bbox)
    frame_interval = 1 / float(rate)
    next_frame_at = time.perf_counter()
    frame_id = 1
    display_times: deque[float] = deque(maxlen=13)
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_id += 1
            result = tracker.update(frame)
            display_times.append(time.perf_counter())
            elapsed = display_times[-1] - display_times[0]
            output_fps = (
                (len(display_times) - 1) / elapsed if elapsed > 0 else None
            )
            draw_result(frame, result, frame_id=frame_id, output_fps=output_fps)
            cv2.imshow("NanoTrack car1", frame)
            now = time.perf_counter()
            # Keep video cadence and reset the deadline if processing overruns.
            next_frame_at = max(next_frame_at + frame_interval, now)
            delay_ms = max(1, round(1000 * (next_frame_at - now)))
            if cv2.waitKey(delay_ms) & 0xFF in (ord("q"), 27):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


def main() -> None:
    """Parse playback options and start tracking."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--rate", choices=("10", "30"), default="30")
    parser.add_argument(
        "--template-mode",
        type=TemplateUpdateMode,
        choices=list(TemplateUpdateMode),
        default=None,
        help="Choose fixed or similarity-gated adaptive template updates.",
    )
    parser.add_argument(
        "--adaptive",
        action="store_true",
        help="Compatibility alias for --template-mode adaptive.",
    )
    args = parser.parse_args()
    if args.adaptive and args.template_mode is not None:
        parser.error("use either --adaptive or --template-mode, not both")
    template_mode = (
        TemplateUpdateMode.ADAPTIVE
        if args.adaptive
        else args.template_mode or params.TEMPLATE_UPDATE_MODE
    )
    play(args.rate, template_mode)


if __name__ == "__main__":
    main()
