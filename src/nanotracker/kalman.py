"""OC-SORT-style Kalman filtering for one bounding box."""

from collections.abc import Sequence

import numpy as np

from nanotracker.scoring import BBox


class OCSortKalmanFilter:
    """Estimate one box with OC-SORT's seven-state constant-velocity model.

    The state is ``[cx, cy, area, aspect_ratio, vx, vy, area_velocity]``.
    Measurements contain only ``[cx, cy, area, aspect_ratio]``. ``predict``
    advances the state without a measurement, while ``correct`` incorporates a
    valid observed box.
    """

    _STATE_SIZE = 7
    _MEASUREMENT_SIZE = 4
    _EPSILON = 1e-6

    def __init__(self, initial_bbox: Sequence[float]) -> None:
        """Initialize the filter from an ``xywh`` bounding box."""
        self._transition = np.eye(self._STATE_SIZE, dtype=np.float64)
        self._transition[0, 4] = 1.0
        self._transition[1, 5] = 1.0
        self._transition[2, 6] = 1.0
        self._measurement_matrix = np.zeros(
            (self._MEASUREMENT_SIZE, self._STATE_SIZE), dtype=np.float64
        )
        self._measurement_matrix[:, : self._MEASUREMENT_SIZE] = np.eye(
            self._MEASUREMENT_SIZE, dtype=np.float64
        )

        self._measurement_noise = np.eye(
            self._MEASUREMENT_SIZE, dtype=np.float64
        )
        self._measurement_noise[2:, 2:] *= 10.0
        self._covariance = np.eye(self._STATE_SIZE, dtype=np.float64)
        self._covariance[4:, 4:] *= 1000.0
        self._covariance *= 10.0
        self._process_noise = np.eye(self._STATE_SIZE, dtype=np.float64)
        self._process_noise[-1, -1] *= 0.01
        self._process_noise[4:, 4:] *= 0.01

        self._state = np.zeros((self._STATE_SIZE, 1), dtype=np.float64)
        self._state[:4] = self._bbox_to_measurement(initial_bbox)
        self._state_before_predict: np.ndarray | None = None

    @property
    def state(self) -> np.ndarray:
        """Return a copy of the seven-element state vector."""
        return self._state[:, 0].copy()

    @property
    def bbox(self) -> BBox:
        """Return the current state converted to an ``xywh`` bbox."""
        return self._state_to_bbox()

    def transform_position(self, homography: np.ndarray) -> BBox:
        """Move the posterior center and its covariance into the next frame."""
        matrix = np.asarray(homography, dtype=np.float64)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise ValueError("homography must be a finite 3x3 matrix")
        cx, cy = self._state[:2, 0]
        point = matrix @ [cx, cy, 1.0]
        if abs(point[2]) < self._EPSILON:
            raise ValueError("homography maps the center to infinity")
        center = point[:2] / point[2]
        jacobian = np.eye(self._STATE_SIZE)
        jacobian[:2, :2] = (
            matrix[:2, :2] - np.outer(center, matrix[2, :2])
        ) / point[2]
        self._covariance = jacobian @ self._covariance @ jacobian.T
        self._state[:2, 0] = center
        return self.bbox

    def predict(self) -> BBox:
        """Advance one frame and return the predicted ``xywh`` box."""
        self._state_before_predict = self._state.copy()
        # Prevent the area velocity from driving the predicted area negative.
        if self._state[2, 0] + self._state[6, 0] <= 0:
            self._state[6, 0] = 0.0
        self._state = self._transition @ self._state
        self._covariance = (
            self._transition @ self._covariance @ self._transition.T
            + self._process_noise
        )
        self._keep_shape_positive()
        return self._state_to_bbox()

    def hold(self, *, freeze_size: bool = False) -> BBox:
        """Keep predicted motion, optionally freezing size at the prior state."""
        if freeze_size:
            if self._state_before_predict is not None:
                self._state[2:4] = self._state_before_predict[2:4]
            self._state[6, 0] = 0.0
        self._state_before_predict = None
        return self._state_to_bbox()

    def correct(
        self,
        measurement_bbox: Sequence[float],
        *,
        max_size_ratio: float = 1.25,
        reset_size: bool = False,
        measurement_noise_multiplier: float = 1.0,
        area_noise_multiplier: float = 1.0,
        recovery_area_ratio: float | None = None,
    ) -> BBox:
        """Apply one valid ``xywh`` measurement and return the filtered box."""
        measurement = self._bbox_to_measurement(measurement_bbox)
        if not np.isfinite(max_size_ratio) or max_size_ratio < 1:
            raise ValueError("max_size_ratio must be finite and >= 1")
        if (
            not np.isfinite(measurement_noise_multiplier)
            or measurement_noise_multiplier <= 0
        ):
            raise ValueError(
                "measurement_noise_multiplier must be finite and positive"
            )
        if not np.isfinite(area_noise_multiplier) or area_noise_multiplier <= 0:
            raise ValueError("area_noise_multiplier must be finite and positive")
        if recovery_area_ratio is not None and (
            not np.isfinite(recovery_area_ratio) or recovery_area_ratio < 1
        ):
            raise ValueError("recovery_area_ratio must be finite and >= 1")
        noise = self._measurement_noise * measurement_noise_multiplier
        noise[2, 2] *= area_noise_multiplier
        observed_size = measurement[2:4].copy()
        for index in (2, 3):
            current = self._state[index, 0]
            measured = measurement[index, 0]
            upper_ratio = max_size_ratio
            if index == 2 and self._state[6, 0] < 0 and recovery_area_ratio is not None:
                upper_ratio = max(max_size_ratio, recovery_area_ratio)
            measurement[index, 0] = np.clip(
                measured, current / max_size_ratio, current * upper_ratio
            )
        innovation = measurement - self._measurement_matrix @ self._state
        system_covariance = (
            self._measurement_matrix
            @ self._covariance
            @ self._measurement_matrix.T
            + noise
        )
        gain = np.linalg.solve(
            system_covariance,
            self._measurement_matrix @ self._covariance,
        ).T
        self._state += gain @ innovation
        identity = np.eye(self._STATE_SIZE, dtype=np.float64)
        residual = identity - gain @ self._measurement_matrix
        self._covariance = residual @ self._covariance
        if reset_size:
            self._state[2:4] = observed_size
            self._state[6, 0] = 0.0
        self._keep_shape_positive()
        self._state_before_predict = None
        return self._state_to_bbox()

    def _keep_shape_positive(self) -> None:
        self._state[2, 0] = max(self._state[2, 0], self._EPSILON)
        self._state[3, 0] = max(self._state[3, 0], self._EPSILON)

    def _state_to_bbox(self) -> BBox:
        center_x, center_y, area, aspect_ratio = self._state[:4, 0]
        width = np.sqrt(area * aspect_ratio)
        height = area / width
        return (
            float(center_x - width / 2.0),
            float(center_y - height / 2.0),
            float(width),
            float(height),
        )

    @staticmethod
    def _bbox_to_measurement(bbox: Sequence[float]) -> np.ndarray:
        """Convert finite positive ``xywh`` to ``[cx, cy, area, ratio]``."""
        values = np.asarray(bbox, dtype=np.float64)
        if values.shape != (4,) or not np.isfinite(values).all():
            raise ValueError("bbox must contain four finite values")
        x, y, width, height = values
        if width <= 0 or height <= 0:
            raise ValueError("bbox width and height must be positive")
        center_x = x + width / 2.0
        center_y = y + height / 2.0
        return np.array(
            [center_x, center_y, width * height, width / height],
            dtype=np.float64,
        ).reshape(4, 1)
