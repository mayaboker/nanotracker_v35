"""Render car1 bounding-box annotations over the clean source video."""

import argparse
import csv
from pathlib import Path

import cv2


def render_annotations(
    video_path: Path,
    annotation_path: Path,
    output_path: Path,
    show: bool = False,
) -> None:
    """Render annotations to a file or display them while the video plays."""
    annotations = {}
    with annotation_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["x_rel"]:
                annotations[int(row["frame"])] = tuple(
                    float(row[key])
                    for key in ("x", "y", "width", "height")
                )

    if not show:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS) or 10.0
    writer = None
    if not show:
        writer = cv2.VideoWriter(
            str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not writer.isOpened():
            capture.release()
            raise RuntimeError(f"Could not create video: {output_path}")

    frame_number = 0
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            frame_number += 1
            if frame_number in annotations:
                x, y, box_width, box_height = annotations[frame_number]
                cv2.rectangle(
                    frame,
                    (round(x), round(y)),
                    (round(x + box_width), round(y + box_height)),
                    (0, 255, 0),
                    2,
                )
            if show:
                cv2.imshow("car1 annotations", frame)
                delay = max(1, round(1000 / fps))
                key = cv2.waitKey(delay) & 0xFF
                if key in (ord("q"), 27):
                    break
            else:
                writer.write(frame)
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
    if frame_number == 0:
        raise RuntimeError(f"No frames were rendered from {video_path}")


def main() -> None:
    """Parse paths and render the annotated video."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, default=Path("data/car1_30hz.mp4"))
    parser.add_argument(
        "--annotations", type=Path, default=Path("data/car1_30hz_annotations.csv")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/car1_30hz_annotated.mp4")
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the annotated video without saving an output file.",
    )
    args = parser.parse_args()
    render_annotations(args.video, args.annotations, args.output, args.show)


if __name__ == "__main__":
    main()
