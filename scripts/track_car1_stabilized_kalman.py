"""Play a video with stabilized NanoTrack and Kalman-guided search."""

import argparse
from collections import deque
import math
from pathlib import Path
import time

import cv2

from nanotracker import _parameters as params
from nanotracker import BBox, NanoTrackORT, TemplateUpdateMode, StabilizedKalmanTracker

try:
    from scripts.track_car1 import draw_bbox_legend, draw_result, first_annotation
except ModuleNotFoundError:
    from track_car1 import draw_bbox_legend, draw_result, first_annotation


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
                    display_success=not tracker.used_estimation,
                    mode=("estimation" if tracker.used_estimation else "corrected"),
                    tracker_bbox=result.bbox,
                )
            else:
                draw_bbox_legend(frame, stabilized=True)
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
