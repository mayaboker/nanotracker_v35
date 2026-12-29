"""NanoTrack composition with camera stabilization and Kalman motion state."""

from collections.abc import Sequence
from time import perf_counter

import numpy as np

from nanotracker import _geometry, kalman, scoring, stabilization
from nanotracker import _tracker as nano_tracker


class StabilizedKalmanTracker:
    """Search from the camera-corrected posterior and fuse visual measurements.

    Kalman correction requires raw template cosine similarity to reach
    ``template_threshold``. Reacquisition also requires a plausible box size.
    Camera motion is compensated on box centers, with size in raw pixels.
    """

    _REACQUISITION_SIZE_RATIO = 1.75
    _SCORE_FLOOR = 0.05
    _AREA_NOISE_MULTIPLIER = 0.25
    _RECOVERY_AREA_RATIO = 2.5

    def __init__(
        self,
        tracker: nano_tracker.NanoTrackORT,
        *,
        template_threshold: float = 0.5,
        stabilizer: stabilization.CameraStabilizer | None = None,
    ) -> None:
        """Compose an existing NanoTrack model with motion compensation."""
        if (
            not np.isfinite(template_threshold)
            or not -1 <= template_threshold <= 1
        ):
            raise ValueError("template_threshold must be in [-1, 1]")
        self._tracker = tracker
        self.template_threshold = float(template_threshold)
        self._stabilizer = stabilizer or stabilization.CameraStabilizer()
        self._kalman: kalman.OCSortKalmanFilter | None = None
        self._last_update_time: float | None = None
        self._low_template_frames = 0
        self._last_confirmed_size = (0.0, 0.0)
        self._estimation_frames = 0

    @property
    def used_estimation(self) -> bool:
        """Return whether the latest output used prediction without correction."""
        return self._estimation_frames > 0

    @property
    def low_template_frames(self) -> int:
        """Return the number of consecutive low-template frames."""
        return self._low_template_frames

    @property
    def bbox(self) -> scoring.BBox:
        """Return the current Kalman bbox in raw-frame coordinates."""
        if self._kalman is None:
            raise RuntimeError("Call init() before using the tracker")
        return self._kalman.bbox

    @property
    def last_score(self) -> scoring.TrackingScore:
        """Return the latest NanoTrack score."""
        return self._tracker.last_score

    def init(self, frame: np.ndarray, bbox: Sequence[float]) -> None:
        """Initialize stabilization, NanoTrack, and the Kalman state."""
        _geometry.validate_frame(frame)
        self._stabilizer.reset()
        self._stabilizer.update_frame_motion(frame)
        self._tracker.init(frame, bbox)
        self._kalman = kalman.OCSortKalmanFilter(bbox)
        self._last_confirmed_size = self._kalman.bbox[2:]
        self._last_update_time = perf_counter()
        self._low_template_frames = 0
        self._estimation_frames = 0

    def update(
        self, frame: np.ndarray, *, dt: float | None = None
    ) -> scoring.TrackingResult:
        """Stabilize, predict, track, gate correction, and return a raw bbox."""
        _geometry.validate_frame(frame)
        motion = self._require_kalman()
        now = perf_counter()
        elapsed = now - self._last_update_time if dt is None else float(dt)
        if not np.isfinite(elapsed) or elapsed < 0:
            raise ValueError("dt must be finite and >= 0")
        self._last_update_time = now

        # 1. Move the search center into the current frame and predict motion.
        self._prepare_search(frame, motion)

        # 2. Measure the candidate box and its visual confidence.
        visual = self._tracker.update(frame, dt=elapsed)

        # 3. Correct the predicted center and size, or freeze size on rejection.
        filtered_bbox = self._update_motion(motion, visual)

        # 4. Return the Kalman box with the visual success flag and score.
        return scoring.TrackingResult(
            success=visual.success, bbox=filtered_bbox, score=visual.score
        )

    def _prepare_search(
        self, frame: np.ndarray, motion: kalman.OCSortKalmanFilter
    ) -> None:
        """Center the raw search on the camera-corrected previous posterior."""
        transform, estimated = self._stabilizer.update_frame_motion(
            frame, motion.bbox
        )
        anchor = (
            motion.transform_position(transform) if estimated else motion.bbox
        )
        self._tracker._set_bbox(anchor)
        motion.predict()

    def _update_motion(
        self, motion: kalman.OCSortKalmanFilter, visual: scoring.TrackingResult
    ) -> scoring.BBox:
        """Gate visual measurements, then scale their noise by reliability."""
        similarity = visual.score.template_similarity
        template_ok = (
            similarity is not None and similarity >= self.template_threshold
        )
        self._low_template_frames = (
            0 if template_ok else self._low_template_frames + 1
        )
        if (
            not visual.success
            or not template_ok
            or (
                self.used_estimation
                and not self._has_plausible_size(visual.bbox)
            )
        ):
            self._estimation_frames += 1
            return motion.hold(freeze_size=True)

        filtered = motion.correct(
            visual.bbox,
            area_noise_multiplier=self._AREA_NOISE_MULTIPLIER,
            recovery_area_ratio=self._RECOVERY_AREA_RATIO,
            measurement_noise_multiplier=1
            / max(visual.score.combined_score, self._SCORE_FLOOR),
        )
        self._last_confirmed_size = filtered[2:]
        self._estimation_frames = 0
        return filtered

    def _has_plausible_size(self, bbox: scoring.BBox) -> bool:
        """Check each candidate dimension against the last confirmed box."""
        limit = self._REACQUISITION_SIZE_RATIO
        return all(
            1 / limit <= candidate / confirmed <= limit
            for candidate, confirmed in zip(bbox[2:], self._last_confirmed_size)
        )

    def _require_kalman(self) -> kalman.OCSortKalmanFilter:
        if self._kalman is None:
            raise RuntimeError("Call init() before using the tracker")
        return self._kalman
