"""Play a video with stabilized NanoTrack and Kalman-guided search."""

import argparse
from collections import deque
from contextlib import nullcontext
import math
from pathlib import Path
import time
from typing import Literal

import cv2

from nanotracker import CameraStabilizer, NanoTrackORT, StabilizedKalmanTracker
from nanotracker._inference import NanoTrackInference
from nanotracker.rknn import NanoTrackRKNN
from nanotracker.video import open_video

try:
    from scripts.track_car1 import draw_result, first_annotation
except ModuleNotFoundError:
    from track_car1 import draw_result, first_annotation


def play(
    video_path: Path,
    bbox: tuple[float, float, float, float],
    template_mode: str,
    stabilization_failure: Literal["skip", "diagnostic", "use"] = "use",
    stabilization_features: Literal["fresh", "reuse"] = "fresh",
    playback_speed: Literal["realtime", "uncapped"] = "realtime",
    *,
    inference: NanoTrackInference | None = None,
    video_backend: str = "opencv",
    loss_timeout: float = 2.0,
) -> None:
    """Track every frame from a first-frame xywh box."""
    capture = open_video(video_path, video_backend)
    try:
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"Could not read the first frame: {video_path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError(
                f"Could not determine the frame rate: {video_path}"
            )

        stabilizer = CameraStabilizer(
            reuse_features=stabilization_features == "reuse"
        )
        tracker = StabilizedKalmanTracker(
            NanoTrackORT(
                appearance_scoring=True,
                template_update_mode=template_mode,
                inference=inference,
            ),
            template_threshold=0.5,
            stabilization_failure=stabilization_failure,
            stabilizer=stabilizer,
            loss_timeout=loss_timeout,
        )
        tracker.init(frame, bbox)
        backend = "RKNN" if isinstance(inference, NanoTrackRKNN) else "ONNX"
        window_name = (
            f"Stabilized NanoTrack Kalman ({backend}) - {video_path.name}"
        )
        frame_interval = 1 / fps
        next_frame_at = time.perf_counter()
        frame_id = 1
        display_times: deque[float] = deque(maxlen=13)
        while True:
            result = (
                tracker.update(frame, dt=frame_interval)
                if frame_id > 1
                else None
            )
            if result is not None:
                display_times.append(time.perf_counter())
                elapsed = display_times[-1] - display_times[0]
                output_fps = (
                    (len(display_times) - 1) / elapsed if elapsed > 0 else None
                )
                mode = "estimated" if tracker.used_estimation else "corrected"
                stabilization = (
                    "ok" if tracker.stabilization_succeeded else "reused"
                )
                features = (
                    "cached" if stabilizer.used_cached_features else "fresh"
                )
                mode += f" | {backend} | GMC {tracker.stabilization_ms:.2f} ms ({features})"
                candidate = tracker.diagnostic_result
                if candidate is not None:
                    mode += " | blue: diagnostic candidate"
                draw_result(
                    frame,
                    result,
                    frame_id=frame_id,
                    output_fps=output_fps,
                    display_success=not tracker.used_estimation,
                    mode=f"{mode} | stabilization={stabilization}",
                    tracker_bbox=(
                        candidate.bbox if candidate is not None else None
                    ),
                )
            cv2.imshow(window_name, frame)
            if playback_speed == "uncapped":
                key = cv2.pollKey()
            else:
                now = time.perf_counter()
                next_frame_at = max(next_frame_at + frame_interval, now)
                delay_ms = max(1, round(1000 * (next_frame_at - now)))
                key = cv2.waitKey(delay_ms)
            if tracker.lost or key & 0xFF in (ord("q"), 27):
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
        "--template-mode", choices=("fixed", "adaptive"), default="fixed"
    )
    parser.add_argument(
        "--stabilization-failure",
        choices=("skip", "diagnostic", "use"),
        default="use",
        help="How to handle frames that reuse the previous camera transform",
    )
    parser.add_argument(
        "--stabilization-features",
        choices=("fresh", "reuse"),
        default="fresh",
        help="Detect fresh corners every frame or reuse accepted optical-flow points",
    )
    parser.add_argument(
        "--playback-speed",
        choices=("realtime", "uncapped"),
        default="realtime",
        help="Pace playback at the video frame rate or process frames as fast as possible",
    )
    parser.add_argument(
        "--rknn-model-dir",
        type=Path,
        help="Use the RK3588 models in this directory instead of ONNX Runtime",
    )
    parser.add_argument(
        "--video-backend",
        choices=("opencv", "mpp", "mpp-rga"),
        default="opencv",
    )
    parser.add_argument(
        "--loss-timeout",
        type=float,
        default=2.0,
        help="Stop after this many seconds of consecutive estimates (default: 2)",
    )
    args = parser.parse_args()
    try:
        bbox = (
            tuple(args.bbox)
            if args.bbox is not None
            else first_annotation(args.annotations)
        )
    except (KeyError, StopIteration):
        parser.error("annotations need a first row with x, y, width, height")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    try:
        if args.rknn_model_dir is not None:
            cv2.setNumThreads(1)
            backend = NanoTrackRKNN(args.rknn_model_dir)
        else:
            backend = nullcontext()
        with backend as inference:
            play(
                args.video,
                bbox,
                args.template_mode,
                args.stabilization_failure,
                args.stabilization_features,
                args.playback_speed,
                inference=inference,
                video_backend=args.video_backend,
                loss_timeout=args.loss_timeout,
            )
    except (ImportError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
