"""Replay an annotated video headlessly on RK3588 and report tracking metrics."""

import argparse
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np

from nanotracker import CameraStabilizer, NanoTrackORT, StabilizedKalmanTracker
from nanotracker._inference import NanoTrackInference
from nanotracker.rknn import NanoTrackRKNN
from nanotracker.video import VideoCapture, open_video

BenchmarkMetrics = dict[str, float | int | str | None]


def read_boxes(path: Path) -> dict[int, np.ndarray]:
    """Read labeled raw-frame boxes, skipping frames without annotations."""
    with path.open(newline="") as handle:
        return {
            int(row["frame"]): np.array(
                [float(row[key]) for key in ("x", "y", "width", "height")]
            )
            for row in csv.DictReader(handle)
            if row["width"]
        }


def benchmark(
    args: argparse.Namespace, models: NanoTrackInference
) -> BenchmarkMetrics:
    """Measure a full video replay, excluding model and tracker initialization."""
    boxes = read_boxes(args.annotations)
    if 1 not in boxes:
        raise ValueError("The annotation CSV needs a box for frame 1")
    tracker = StabilizedKalmanTracker(
        NanoTrackORT(inference=models, template_update_mode="adaptive"),
        stabilizer=CameraStabilizer(reuse_features=True),
    )
    capture = open_video(args.video, args.video_backend)
    try:
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"Could not read {args.video}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise RuntimeError(f"Invalid reported frame rate for {args.video}")
        tracker.init(frame, boxes[1])
        return replay(capture, tracker, boxes, fps, args.playback_speed)
    finally:
        capture.release()


def replay(
    capture: VideoCapture,
    tracker: StabilizedKalmanTracker,
    boxes: dict[int, np.ndarray],
    fps: float,
    speed: str,
) -> BenchmarkMetrics:
    """Process each source frame once and score the resulting raw-frame box."""
    processing_ms = []
    stabilization_ms = []
    errors = []
    overlaps = []
    estimates = stabilization_failures = deadline_misses = 0
    frame_id = 1
    interval = 1 / fps
    start = time.perf_counter()
    cpu_start = time.process_time()
    while True:
        frame_start = time.perf_counter()
        ok, frame = capture.read()
        if not ok:
            break
        frame_id += 1
        result = tracker.update(frame, dt=interval)
        processing_ms.append((time.perf_counter() - frame_start) * 1000)
        stabilization_ms.append(tracker.stabilization_ms)
        estimates += tracker.used_estimation
        stabilization_failures += not tracker.stabilization_succeeded
        if frame_id in boxes:
            expected = boxes[frame_id]
            actual = np.asarray(result.bbox)
            expected_center = expected[:2] + expected[2:] / 2
            actual_center = actual[:2] + actual[2:] / 2
            errors.append(np.linalg.norm(expected_center - actual_center))
            overlap = np.minimum(
                expected[:2] + expected[2:], actual[:2] + actual[2:]
            )
            overlap -= np.maximum(expected[:2], actual[:2])
            intersection = np.maximum(overlap, 0).prod()
            overlaps.append(
                intersection
                / (expected[2:].prod() + actual[2:].prod() - intersection)
            )
        if speed == "realtime":
            remaining = start + (frame_id - 1) * interval - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
            else:
                deadline_misses += 1

    elapsed = time.perf_counter() - start
    cpu_seconds = time.process_time() - cpu_start
    if not processing_ms:
        raise RuntimeError("Video needs at least two frames")
    return {
        "playback_speed": speed,
        "source_fps": fps,
        "decoded_frames": frame_id,
        "process_cpu_ms_per_frame": cpu_seconds * 1000 / (frame_id - 1),
        "tracked_frames": frame_id - 1,
        "annotated_frames_scored": len(overlaps),
        "elapsed_seconds": elapsed,
        "achieved_fps": (frame_id - 1) / elapsed,
        "decode_and_tracking_median_ms": float(np.median(processing_ms)),
        "decode_and_tracking_p95_ms": float(np.percentile(processing_ms, 95)),
        "stabilization_median_ms": float(np.median(stabilization_ms)),
        "stabilization_p95_ms": float(np.percentile(stabilization_ms, 95)),
        "estimated_frames": estimates,
        "stabilization_failures": stabilization_failures,
        "paced_deadline_misses": (
            deadline_misses if speed == "realtime" else None
        ),
        "mean_iou": float(np.mean(overlaps)) if overlaps else None,
        "iou_at_least_0_5_rate": (
            float(np.mean(np.array(overlaps) >= 0.5)) if overlaps else None
        ),
        "final_labeled_frame_iou": float(overlaps[-1]) if overlaps else None,
        "final_labeled_frame_center_error_px": (
            float(errors[-1]) if errors else None
        ),
        "mean_center_error_px": float(np.mean(errors)) if errors else None,
        "center_within_20px_rate": (
            float(np.mean(np.array(errors) <= 20)) if errors else None
        ),
    }


def main() -> None:
    """Run the board benchmark and print a machine-readable summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--model-dir", type=Path, default=Path("models/rknn"))
    parser.add_argument(
        "--playback-speed", choices=("realtime", "uncapped"), required=True
    )
    parser.add_argument(
        "--video-backend",
        choices=("opencv", "mpp", "mpp-rga"),
        default="opencv",
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with NanoTrackRKNN(args.model_dir) as models:
        result = benchmark(args, models)
    result["video_backend"] = args.video_backend
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
