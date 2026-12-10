"""NanoTrack composition with camera stabilization and Kalman motion state."""

from collections.abc import Sequence
from math import isclose, isfinite
from time import perf_counter
from typing import Literal

import numpy as np

from nanotracker import _geometry, kalman, scoring, stabilization
from nanotracker import tracker as nano_tracker


class StabilizedKalmanTracker:
    """Run NanoTrack on raw frames and compensate camera motion in Kalman.

    Kalman correction requires raw template cosine similarity to reach
    ``template_threshold``. Reacquisition also requires a plausible box size.
    Camera motion is compensated on box centers, with size in raw pixels.
    """

    _REACQUISITION_SIZE_RATIO = 1.75
    _EXTENDED_LOSS_FRAMES = 15

    def __init__(
        self,
        tracker: nano_tracker.NanoTrackORT,
        *,
        template_threshold: float = 0.5,
        stabilization_failure: Literal["skip", "diagnostic", "use"] = "use",
        stabilizer: stabilization.CameraStabilizer | None = None,
        loss_timeout: float | None = None,
    ) -> None:
        """Compose an existing NanoTrack model with motion compensation."""
        if not np.isfinite(template_threshold) or not -1 <= template_threshold <= 1:
            raise ValueError("template_threshold must be in [-1, 1]")
        if stabilization_failure not in ("skip", "diagnostic", "use"):
            raise ValueError("stabilization_failure must be skip, diagnostic, or use")
        if loss_timeout is not None and (
            not isfinite(loss_timeout) or loss_timeout <= 0
        ):
            raise ValueError("loss_timeout must be finite and positive")
        self._loss_timeout = loss_timeout
        self._unobserved_seconds = 0.0
        self._tracker = tracker
        self.stabilization_failure = stabilization_failure
        self.stabilization_succeeded = False
        self.stabilization_ms = 0.0
        self.diagnostic_result: scoring.TrackingResult | None = None
        self.template_threshold = float(template_threshold)
        self._stabilizer = stabilizer or stabilization.CameraStabilizer()
        self._kalman: kalman.OCSortKalmanFilter | None = None
        self._homography = np.eye(3, dtype=np.float64)
        self._last_update_time: float | None = None
        self._low_template_frames = 0
        self._search_from_prediction = False
        self._last_confirmed_size = (0.0, 0.0)
        self._estimation_frames = 0
        self._filter_search_size = False

    @property
    def used_estimation(self) -> bool:
        """Return whether the latest output used prediction without correction."""
        return self._estimation_frames > 0

    @property
    def lost(self) -> bool:
        """Return whether consecutive prediction time reached the timeout."""
        timeout = self._loss_timeout
        return timeout is not None and (
            self._unobserved_seconds >= timeout
            or isclose(self._unobserved_seconds, timeout, rel_tol=1e-12)
        )

    @property
    def low_template_frames(self) -> int:
        """Return the number of consecutive low-template frames."""
        return self._low_template_frames

    @property
    def bbox(self) -> scoring.BBox:
        """Return the current Kalman bbox in raw-frame coordinates."""
        if self._kalman is None:
            raise RuntimeError("Call init() before using the tracker")
        return self._to_raw_bbox(self._kalman_bbox())

    @property
    def last_score(self) -> scoring.TrackingScore:
        """Return the latest NanoTrack score."""
        return self._tracker.last_score

    def init(self, frame: np.ndarray, bbox: Sequence[float]) -> None:
        """Initialize stabilization, NanoTrack, and the Kalman state."""
        _geometry.validate_frame(frame)
        homography, self.stabilization_succeeded = (
            self._stabilizer.update_transform(frame)
        )
        self.diagnostic_result = None
        stabilized_bbox = _transform_center(bbox, homography)
        self._tracker.init(frame, bbox)
        self._kalman = kalman.OCSortKalmanFilter(stabilized_bbox)
        self._last_confirmed_size = stabilized_bbox[2:]
        self._homography = homography
        self._last_update_time = perf_counter()
        self._unobserved_seconds = 0.0
        self._low_template_frames = 0
        self._search_from_prediction = False
        self._estimation_frames = 0
        self._filter_search_size = False

    def update(
        self, frame: np.ndarray, *, dt: float | None = None
    ) -> scoring.TrackingResult:
        """Track one frame and return its raw-frame box and scores.

        Args:
            frame: Next BGR frame.
            dt: Seconds since the previous frame. Defaults to wall-clock time.

        Returns:
            Tracking result for this frame, including the frame that reaches
            the loss timeout. Check `lost` before submitting another frame.

        Raises:
            RuntimeError: If the tracker has lost the target or needs init.
            ValueError: If the frame or elapsed time is invalid.
        """
        if self.lost:
            raise RuntimeError("Target lost. Call init() before tracking again")
        _geometry.validate_frame(frame)
        motion = self._require_kalman()
        now = perf_counter()
        elapsed = now - self._last_update_time if dt is None else float(dt)
        if not np.isfinite(elapsed) or elapsed < 0:
            raise ValueError("dt must be finite and >= 0")
        self._last_update_time = now

        stabilization_started = perf_counter()
        self._homography, self.stabilization_succeeded = (
            self._stabilizer.update_transform(frame)
        )
        self.stabilization_ms = (perf_counter() - stabilization_started) * 1000
        self.diagnostic_result = None
        prediction = motion.predict()
        if not self.stabilization_succeeded and self.stabilization_failure != "use":
            if self.stabilization_failure == "diagnostic":
                self.diagnostic_result = self._tracker.diagnose(frame, dt=elapsed)
            self._search_from_prediction = True
            self._low_template_frames += 1
            score = (
                self.diagnostic_result.score
                if self.diagnostic_result is not None
                else scoring.TrackingScore(0.0, None, None, 0.0, False, False)
            )
            return scoring.TrackingResult(
                success=False,
                bbox=self._estimate_bbox(motion, elapsed),
                score=score,
            )
        if self._search_from_prediction:
            self._tracker._set_bbox(self._to_raw_bbox(prediction))
        result = self._tracker.update(frame, dt=elapsed)

        template_score = result.score.template_similarity
        if template_score is None or template_score < self.template_threshold:
            self._low_template_frames += 1
        else:
            self._low_template_frames = 0
        can_correct = (
            result.success
            and template_score is not None
            and template_score >= self.template_threshold
        )
        reacquiring = self.used_estimation
        if reacquiring:
            can_correct = can_correct and self._has_plausible_size(result.bbox)
        if can_correct:
            measurement = _transform_center(result.bbox, self._homography)
            filtered_bbox = motion.correct(measurement, reset_size=reacquiring)
            self._last_confirmed_size = filtered_bbox[2:]
            if self._estimation_frames >= self._EXTENDED_LOSS_FRAMES:
                self._filter_search_size = True
            if self._filter_search_size:
                self._update_search_size(result.bbox)
            self._estimation_frames = 0
            self._unobserved_seconds = 0.0
            output_bbox = self._to_raw_bbox(filtered_bbox)
        else:
            output_bbox = self._estimate_bbox(motion, elapsed)
        # Keep a valid candidate for reacquisition, even during estimation.
        self._search_from_prediction = not result.success

        return scoring.TrackingResult(
            success=result.success,
            bbox=output_bbox,
            score=result.score,
        )

    def _estimate_bbox(
        self, motion: kalman.OCSortKalmanFilter, elapsed: float
    ) -> scoring.BBox:
        """Retain predicted center motion and freeze size on an unobserved frame."""
        self._estimation_frames += 1
        self._unobserved_seconds += elapsed
        return self._to_raw_bbox(motion.hold(freeze_size=True))

    def _update_search_size(self, bbox: scoring.BBox) -> None:
        """Use the filtered size for the next crop around NanoTrack's center."""
        x, y, width, height = bbox
        filtered_width, filtered_height = self._last_confirmed_size
        self._tracker._set_bbox(
            (
                x + (width - filtered_width) / 2,
                y + (height - filtered_height) / 2,
                filtered_width,
                filtered_height,
            )
        )

    def _has_plausible_size(self, bbox: scoring.BBox) -> bool:
        """Check each candidate dimension against the last confirmed box."""
        limit = self._REACQUISITION_SIZE_RATIO
        return all(
            1 / limit <= candidate / confirmed <= limit
            for candidate, confirmed in zip(bbox[2:], self._last_confirmed_size)
        )

    def _kalman_bbox(self) -> scoring.BBox:
        return self._require_kalman().bbox

    def _to_raw_bbox(self, bbox: scoring.BBox) -> scoring.BBox:
        return _transform_center(bbox, np.linalg.inv(self._homography))

    def _require_kalman(self) -> kalman.OCSortKalmanFilter:
        if self._kalman is None:
            raise RuntimeError("Call init() before using the tracker")
        return self._kalman


def _transform_center(
    bbox: Sequence[float], homography: np.ndarray
) -> scoring.BBox:
    """Map a box center while retaining its raw-frame width and height."""
    x, y, width, height = map(float, bbox)
    center = homography @ (x + width / 2, y + height / 2, 1.0)
    return (
        float(center[0] / center[2] - width / 2),
        float(center[1] / center[2] - height / 2),
        width,
        height,
    )
