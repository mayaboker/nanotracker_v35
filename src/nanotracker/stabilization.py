"""Camera-motion compensation using feature-based homography estimation."""

from collections.abc import Sequence

import cv2
import numpy as np

from nanotracker import _geometry
from nanotracker import _parameters as params
from nanotracker.scoring import BBox


class CameraStabilizer:
    """Warp each frame into the coordinate system of the first frame."""

    _ESTIMATION_SCALE = params.ESTIMATION_SCALE

    def __init__(
        self,
        *,
        max_corners: int = params.MAX_CORNERS,
        quality_level: float = params.CORNER_QUALITY,
        min_distance: float = params.MIN_CORNER_DISTANCE,
        ransac_threshold: float = params.RANSAC_THRESHOLD,
        min_inliers: int = params.MIN_INLIERS,
    ) -> None:
        """Configure feature tracking and RANSAC homography estimation."""
        if max_corners < 4:
            raise ValueError("max_corners must be >= 4")
        if not 0 < quality_level <= 1:
            raise ValueError("quality_level must be in (0, 1]")
        if min_distance <= 0 or ransac_threshold <= 0:
            raise ValueError(
                "min_distance and ransac_threshold must be positive"
            )
        if min_inliers < 4:
            raise ValueError("min_inliers must be >= 4")
        self._max_corners = max_corners
        self._quality_level = quality_level
        self._min_distance = min_distance * self._ESTIMATION_SCALE
        self._ransac_threshold = ransac_threshold * self._ESTIMATION_SCALE
        self._min_inliers = min_inliers
        self.reset()

    def reset(self) -> None:
        """Start a fresh camera reference on the next frame."""
        self._previous_gray: np.ndarray | None = None
        self._current_to_reference = np.eye(3, dtype=np.float64)
        self._frame_shape: tuple[int, ...] | None = None

    def stabilize(
        self, frame: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Return a frame warped to the first frame and its homography.

        The boolean is ``False`` for initialization or when feature matching
        fails. In either case, the last valid accumulated transform is used.
        """
        first_frame = self._previous_gray is None
        homography, estimated = self.update_transform(frame)
        if first_frame:
            return frame.copy(), homography, estimated

        height, width = frame.shape[:2]
        stabilized = cv2.warpPerspective(
            frame,
            homography,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return stabilized, homography, estimated

    def update_transform(self, frame: np.ndarray) -> tuple[np.ndarray, bool]:
        """Advance camera tracking and return the transform and success flag.

        The transform maps the current frame to the first frame. The flag is
        false on initialization or when the previous transform is reused.
        """
        _, estimated = self.update_frame_motion(frame)
        return self._current_to_reference.copy(), estimated

    def update_frame_motion(
        self, frame: np.ndarray, previous_bbox: Sequence[float] | None = None
    ) -> tuple[np.ndarray, bool]:
        """Return previous-to-current motion in full-resolution pixels.

        Exclude the previous target from background features. A missing or
        unreliable estimate advances the frame history with an identity step.
        """
        _geometry.validate_frame(frame)
        if self._frame_shape is not None and frame.shape != self._frame_shape:
            raise ValueError("all frames must have the same shape")
        reduced = cv2.resize(
            frame,
            None,
            fx=self._ESTIMATION_SCALE,
            fy=self._ESTIMATION_SCALE,
            interpolation=cv2.INTER_AREA,
        )
        gray = cv2.cvtColor(reduced, cv2.COLOR_BGR2GRAY)
        previous = self._previous_gray
        self._previous_gray = gray
        self._frame_shape = frame.shape
        if previous is None:
            return np.eye(3), False

        # OpenCV resizes about pixel centers.
        scale = self._ESTIMATION_SCALE
        offset = (scale - 1) / 2
        reduction = np.array(
            [[scale, 0, offset], [0, scale, offset], [0, 0, 1]]
        )
        mask = np.full(gray.shape, 255, dtype=np.uint8)
        if previous_bbox is not None:
            x, y, width, height = previous_bbox
            left, top = np.floor(np.array([x, y]) * scale + offset).astype(int)
            right, bottom = np.ceil(
                np.array([x + width, y + height]) * scale + offset
            ).astype(int)
            mask[
                max(0, top) : max(0, bottom + 1),
                max(0, left) : max(0, right + 1),
            ] = 0

        reduced_motion = self._estimate_previous_to_current(
            previous, gray, mask
        )
        if reduced_motion is None:
            return np.eye(3), False
        motion = np.linalg.solve(reduction, reduced_motion @ reduction)
        height, width = frame.shape[:2]
        bounds = [[0, 0], [width, 0], [width, height], [0, height]]
        if previous_bbox is not None:
            x, y, w, h = previous_bbox
            bounds.append([x + w / 2, y + h / 2])
        # A denominator crossing zero puts a projective horizon in the image.
        denominators = np.asarray(bounds) @ motion[2, :2] + motion[2, 2]
        if (
            denominators.min() <= params.MIN_PROJECTIVE_DEPTH
            or np.linalg.cond(motion) > params.MAX_HOMOGRAPHY_CONDITION
        ):
            return np.eye(3), False
        accumulated = self._current_to_reference @ np.linalg.inv(motion)
        self._current_to_reference = accumulated / np.max(np.abs(accumulated))
        return motion, True

    @staticmethod
    def transform_bbox(bbox: Sequence[float], homography: np.ndarray) -> BBox:
        """Transform an ``xywh`` bbox into the stabilized coordinate system."""
        values = np.asarray(bbox, dtype=np.float64)
        matrix = np.asarray(homography, dtype=np.float64)
        if values.shape != (4,) or not np.isfinite(values).all():
            raise ValueError("bbox must contain four finite values")
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise ValueError("homography must be a finite 3x3 matrix")
        x, y, width, height = values
        if width <= 0 or height <= 0:
            raise ValueError("bbox width and height must be positive")
        corners = np.array(
            [
                [
                    [x, y],
                    [x + width, y],
                    [x + width, y + height],
                    [x, y + height],
                ]
            ],
            dtype=np.float64,
        )
        transformed = cv2.perspectiveTransform(corners, matrix)[0]
        left, top = transformed.min(axis=0)
        right, bottom = transformed.max(axis=0)
        return BBox(float(left), float(top), float(right - left), float(bottom - top))

    def _background_corners(
        self, previous: np.ndarray, mask: np.ndarray
    ) -> np.ndarray | None:
        height, width = previous.shape
        # Give each quadrant a feature budget so one textured object cannot
        # consume every corner before robust fitting.
        groups = []
        for index in range(4):
            row, col = divmod(index, 2)
            y, bottom = row * height // 2, (row + 1) * height // 2
            x, right = col * width // 2, (col + 1) * width // 2
            points = cv2.goodFeaturesToTrack(
                previous[y:bottom, x:right],
                maxCorners=(self._max_corners + 3 - index) // 4,
                qualityLevel=self._quality_level,
                minDistance=self._min_distance,
                mask=mask[y:bottom, x:right],
            )
            if points is not None:
                groups.append(points + np.array([x, y], dtype=np.float32))
        if not groups:
            return None
        return np.concatenate(groups)

    def _estimate_previous_to_current(
        self, previous: np.ndarray, current: np.ndarray, mask: np.ndarray
    ) -> np.ndarray | None:
        points = self._background_corners(previous, mask)
        if points is None:
            return None
        tracked, status, _ = cv2.calcOpticalFlowPyrLK(
            previous, current, points, None
        )
        if tracked is None or status is None:
            return None
        # Remove inconsistent matches before fitting a global motion model.
        back, reverse_status, _ = cv2.calcOpticalFlowPyrLK(
            current, previous, tracked, None
        )
        if back is None or reverse_status is None:
            return None
        round_trip_error = np.linalg.norm(
            (back - points).reshape(-1, 2), axis=1
        )
        valid = (
            status.ravel().astype(bool)
            & reverse_status.ravel().astype(bool)
            & (round_trip_error <= self._ransac_threshold)
        )
        source = points[valid].reshape(-1, 2)
        destination = tracked[valid].reshape(-1, 2)
        if len(source) < self._min_inliers:
            return None
        matrix, inliers = cv2.findHomography(
            source, destination, cv2.RANSAC, self._ransac_threshold
        )
        if matrix is None or inliers is None or not np.isfinite(matrix).all():
            return None
        support = source[inliers.ravel().astype(bool)]
        if (
            len(support) < self._min_inliers
            or len(support) < params.MIN_INLIER_FRACTION * len(source)
        ):
            return None
        height, width = previous.shape
        quadrants = (support[:, 0] >= width / 2).astype(int)
        quadrants += 2 * (support[:, 1] >= height / 2)
        if np.unique(quadrants).size < params.MIN_INLIER_QUADRANTS:
            return None
        return matrix
