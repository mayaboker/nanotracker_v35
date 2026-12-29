"""NanoTrack composition with camera stabilization and Kalman motion state."""

from collections import deque
from collections.abc import Sequence
from time import perf_counter

import numpy as np

from nanotracker import _geometry, kalman, scoring, stabilization
from nanotracker import tracker as nano_tracker


class StabilizedKalmanTracker:
    """Search from the camera-corrected posterior and fuse visual measurements.

    Kalman correction requires raw template cosine similarity to reach
    ``template_threshold``. Reacquisition also requires a plausible box size.
    Camera motion is compensated on box centers, with size in raw pixels.
    """

    _REACQUISITION_SIZE_RATIO = 1.75
    _SCORE_FLOOR = 0.05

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
        self._size_history: deque[tuple[float, float]] = deque(maxlen=30)
        self._smaller_sizes: deque[tuple[float, float]] = deque(maxlen=5)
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
        self._size_history.clear()
        self._size_history.append(self._last_confirmed_size)
        self._smaller_sizes.clear()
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

        extent = self._prepare_search(frame, motion)
        visual = self._tracker.update(frame, dt=elapsed, search_extent=extent)
        filtered_bbox = self._update_motion(motion, visual)
        return scoring.TrackingResult(
            success=visual.success, bbox=filtered_bbox, score=visual.score
        )

    def _prepare_search(
        self, frame: np.ndarray, motion: kalman.OCSortKalmanFilter
    ) -> np.ndarray | None:
        """Center the raw search on the camera-corrected previous posterior."""
        previous = motion.bbox
        transform, estimated = self._stabilizer.update_frame_motion(
            frame, previous
        )
        anchor = motion.transform_position(transform) if estimated else previous
        self._tracker._set_bbox(anchor)
        motion.predict()
        if not estimated:
            return None
        return self._projected_search_extent(previous, anchor, transform)

    def _projected_search_extent(
        self,
        previous: scoring.BBox,
        anchor: scoring.BBox,
        transform: np.ndarray,
    ) -> np.ndarray | None:
        """Size the crop symmetrically about the separately projected center."""
        x, y, width, height = previous
        center = np.array([x + width / 2, y + height / 2])
        half_size = np.array(self._last_confirmed_size) / 2
        corners = center + half_size * np.array(
            [[-1, -1], [1, -1], [1, 1], [-1, 1]]
        )
        projected = corners @ transform[:, :2].T + transform[:, 2]
        depth = projected[:, 2]
        if not (np.all(depth > 1e-6) or np.all(depth < -1e-6)):
            return None
        anchor_center = np.array(anchor[:2]) + np.array(anchor[2:]) / 2
        offsets = projected[:, :2] / depth[:, None] - anchor_center
        return 2 * np.max(np.abs(offsets), axis=0)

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
            self._smaller_sizes.clear()
            self._estimation_frames += 1
            return motion.hold(freeze_size=True)

        held_size = self._size_to_hold(visual.bbox[2:])
        filtered = motion.correct(
            visual.bbox,
            hold_size=held_size,
            measurement_noise_multiplier=1
            / max(visual.score.combined_score, self._SCORE_FLOOR),
        )
        self._last_confirmed_size = filtered[2:]
        if held_size is None:
            self._size_history.append(self._last_confirmed_size)
        self._estimation_frames = 0
        return filtered

    def _size_to_hold(
        self, measured: tuple[float, float]
    ) -> tuple[float, float] | None:
        """Hold the median-area size until a sustained scale decrease is seen."""
        sizes = np.asarray(self._size_history)
        trusted = sizes[np.argsort(sizes.prod(axis=1))[len(sizes) // 2]]
        if measured[0] * measured[1] < 0.65 * trusted.prod():
            self._smaller_sizes.append(measured)
            batch = np.asarray(self._smaller_sizes)
            if len(batch) < self._smaller_sizes.maxlen or np.any(
                batch.max(axis=0) > 1.20 * batch.min(axis=0)
            ):
                return float(trusted[0]), float(trusted[1])
            self._size_history.clear()
        self._smaller_sizes.clear()
        return None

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
