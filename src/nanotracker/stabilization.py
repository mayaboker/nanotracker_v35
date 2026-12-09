"""Camera-motion compensation using feature-based homography estimation."""

from collections.abc import Sequence

import cv2
import numpy as np

from nanotracker.scoring import BBox


class CameraStabilizer:
    """Warp each frame into the coordinate system of the first frame."""

    _ESTIMATION_SCALE = 0.5

    def __init__(
        self,
        *,
        max_corners: int = 150,
        quality_level: float = 0.01,
        min_distance: float = 7.0,
        ransac_threshold: float = 3.0,
        min_inliers: int = 8,
        reuse_features: bool = False,
    ) -> None:
        """Configure feature tracking and RANSAC homography estimation."""
        if max_corners < 4:
            raise ValueError("max_corners must be >= 4")
        if not 0 < quality_level <= 1:
            raise ValueError("quality_level must be in (0, 1]")
        if min_distance <= 0 or ransac_threshold <= 0:
            raise ValueError("min_distance and ransac_threshold must be positive")
        if min_inliers < 4:
            raise ValueError("min_inliers must be >= 4")
        self._max_corners = max_corners
        self._quality_level = quality_level
        self._min_distance = min_distance * self._ESTIMATION_SCALE
        self._ransac_threshold = ransac_threshold * self._ESTIMATION_SCALE
        self._min_inliers = min_inliers
        self._reuse_features = reuse_features
        self._refresh_below = min(100, max_corners)
        self._tracked_points: np.ndarray | None = None
        self.used_cached_features = False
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
        self._validate_frame(frame)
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
        if self._previous_gray is None:
            self._previous_gray = gray
            self._frame_shape = frame.shape
            return self._current_to_reference.copy(), False

        homography = self._estimate_previous_to_current(gray)
        estimated = homography is not None
        if estimated:
            # Convert translation back to source pixels. Uniform downsampling
            # leaves the rotation unchanged.
            homography[:2, 2] /= self._ESTIMATION_SCALE
            self._current_to_reference = (
                self._current_to_reference @ np.linalg.inv(homography)
            )
        self._previous_gray = gray
        return self._current_to_reference.copy(), estimated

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
            [[[x, y], [x + width, y], [x + width, y + height], [x, y + height]]],
            dtype=np.float64,
        )
        transformed = cv2.perspectiveTransform(corners, matrix)[0]
        left, top = transformed.min(axis=0)
        right, bottom = transformed.max(axis=0)
        return float(left), float(top), float(right - left), float(bottom - top)

    def _estimate_previous_to_current(
        self, current_gray: np.ndarray
    ) -> np.ndarray | None:
        points = self._tracked_points
        self._tracked_points = None
        self.used_cached_features = (
            points is not None and len(points) >= self._refresh_below
        )
        if not self.used_cached_features:
            points = cv2.goodFeaturesToTrack(
                self._previous_gray,
                maxCorners=self._max_corners,
                qualityLevel=self._quality_level,
                minDistance=self._min_distance,
            )
        if points is None or len(points) < 4:
            return None
        tracked, status, _ = cv2.calcOpticalFlowPyrLK(
            self._previous_gray, current_gray, points, None
        )
        if tracked is None or status is None:
            return None
        valid = status.ravel().astype(bool)
        previous_points = points[valid]
        current_points = tracked[valid]
        if len(previous_points) < 4:
            return None
        affine, inliers = cv2.estimateAffinePartial2D(
            previous_points,
            current_points,
            method=cv2.RANSAC,
            ransacReprojThreshold=self._ransac_threshold,
        )
        if (
            affine is None
            or inliers is None
            or int(inliers.sum()) < self._min_inliers
        ):
            return None
        if not np.isfinite(affine).all():
            return None
        # Keep camera compensation rigid so accumulated scale cannot drift.
        rotation, _, rotation_transpose = np.linalg.svd(affine[:, :2])
        rigid = rotation @ rotation_transpose
        if np.linalg.det(rigid) < 0:
            rotation[:, -1] *= -1
            rigid = rotation @ rotation_transpose
        homography = np.eye(3, dtype=np.float64)
        homography[:2, :2] = rigid
        homography[:2, 2] = affine[:, 2]
        if self._reuse_features:
            accepted = inliers.ravel().astype(bool)
            self._tracked_points = current_points[accepted].reshape(-1, 1, 2)
        return homography

    @staticmethod
    def _validate_frame(frame: np.ndarray) -> None:
        if (
            not isinstance(frame, np.ndarray)
            or frame.dtype != np.uint8
            or frame.ndim != 3
            or frame.shape[2] != 3
            or min(frame.shape[:2]) < 10
        ):
            raise ValueError("frame must be a uint8 BGR image at least 10x10")
