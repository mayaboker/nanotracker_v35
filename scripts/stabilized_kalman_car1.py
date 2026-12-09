"""Play a car sequence with camera stabilization before Kalman filtering."""

import argparse
from collections import deque
import time
from pathlib import Path

import cv2
import numpy as np

from nanotracker import CameraStabilizer, OCSortKalmanFilter

try:
    from scripts.kalman_car1 import (
        bbox_iou,
        draw_result,
        measurement_for_frame,
        read_annotations,
    )
except ModuleNotFoundError:
    from kalman_car1 import (
        bbox_iou,
        draw_result,
        measurement_for_frame,
        read_annotations,
    )


def play(rate: str, sequence: str = "car1") -> None:
    """Play stabilized frames with ground-truth Kalman measurements."""
    root = Path(__file__).resolve().parents[1]
    video_path = root / "data" / f"{sequence}_{rate}hz.mp4"
    annotation_path = root / "data" / f"{sequence}_{rate}hz_annotations.csv"
    annotations = read_annotations(annotation_path)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    ok, frame = capture.read()
    if not ok:
        capture.release()
        raise RuntimeError(f"Could not read the first frame: {video_path}")

    stabilizer = CameraStabilizer()
    homography, _ = stabilizer.update_transform(frame)
    raw_measurement = measurement_for_frame(annotations.get(1), frame.shape)
    measurement = (
        None
        if raw_measurement is None
        else CameraStabilizer.transform_bbox(raw_measurement, homography)
    )
    if measurement is None:
        capture.release()
        raise RuntimeError("Frame 1 must contain a visible ground-truth bbox")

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
                homography, _ = stabilizer.update_transform(frame)
                prediction = kalman.predict()
                raw_measurement = measurement_for_frame(
                    annotations.get(frame_id), frame.shape
                )
                measurement = (
                    None
                    if raw_measurement is None
                    else CameraStabilizer.transform_bbox(
                        raw_measurement, homography
                    )
                )
                if measurement is None:
                    output_bbox = prediction
                    iou = None
                    status = "missing, predicted"
                else:
                    output_bbox = kalman.correct(measurement)
                    iou = bbox_iou(output_bbox, measurement)
                    status = "corrected, homography"

            # Kalman lives in stabilized coordinates; draw its result on the
            # familiar raw movie by mapping it back through inverse homography.
            display_bbox = CameraStabilizer.transform_bbox(
                output_bbox, np.linalg.inv(homography)
            )
            display_times.append(time.perf_counter())
            elapsed = display_times[-1] - display_times[0]
            output_fps = (
                (len(display_times) - 1) / elapsed if elapsed > 0 else None
            )
            draw_result(
                frame,
                display_bbox,
                frame_id=frame_id,
                output_fps=output_fps,
                iou=iou,
                measurement_status=status,
            )
            cv2.imshow(f"Homography OC-SORT Kalman {sequence}", frame)
            now = time.perf_counter()
            # Keep playback cadence and recover when processing overruns.
            next_frame_at = max(next_frame_at + frame_interval, now)
            delay_ms = max(1, round(1000 * (next_frame_at - now)))
            if cv2.waitKey(delay_ms) & 0xFF in (ord("q"), 27):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


def main() -> None:
    """Parse playback options and start the stabilized Kalman demo."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--rate", choices=("10", "30"), default="30")
    parser.add_argument("--sequence", choices=("car1", "car9"), default="car1")
    args = parser.parse_args()
    play(args.rate, args.sequence)


if __name__ == "__main__":
    main()
