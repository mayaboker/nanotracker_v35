"""Play car1 with stabilized NanoTrack and Kalman-guided search."""

import argparse
from collections import deque
import time
from pathlib import Path

import cv2

from nanotracker import NanoTrackORT, StabilizedKalmanTracker

try:
    from scripts.track_car1 import draw_result, first_annotation
except ModuleNotFoundError:
    from track_car1 import draw_result, first_annotation


def play(rate: str, template_mode: str) -> None:
    """Run the combined stabilization, NanoTrack, and Kalman loop."""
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

    tracker = StabilizedKalmanTracker(
        NanoTrackORT(
            appearance_scoring=True,
            template_update_mode=template_mode,
        ),
        template_threshold=0.5,
    )
    tracker.init(frame, bbox)
    frame_interval = 1 / float(rate)
    next_frame_at = time.perf_counter()
    frame_id = 1
    display_times: deque[float] = deque(maxlen=13)
    try:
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
                    display_success=not tracker.used_estimation,
                    mode=("estimation" if tracker.used_estimation else "corrected"),
                    tracker_bbox=result.bbox,
                )
            cv2.imshow("Stabilized NanoTrack Kalman car1", frame)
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
    parser.add_argument("--rate", choices=("10", "30"), default="30")
    parser.add_argument(
        "--template-mode", choices=("fixed", "adaptive"), default="fixed"
    )
    args = parser.parse_args()
    play(args.rate, args.template_mode)


if __name__ == "__main__":
    main()
