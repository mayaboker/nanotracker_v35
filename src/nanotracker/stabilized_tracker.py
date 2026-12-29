"""NanoTrack composition with camera stabilization and Kalman motion state."""

from collections.abc import Sequence
from time import perf_counter

import numpy as np

from nanotracker import _parameters as params
from nanotracker import _geometry, kalman, scoring, stabilization
from nanotracker import _tracker as nano_tracker


class StabilizedKalmanTracker:
    """Search from the camera-corrected posterior and fuse visual measurements.

    Kalman correction requires raw template cosine similarity to reach
    ``template_threshold``. Reacquisition also requires a plausible box size.
    Camera motion is compensated on box centers, with size in raw pixels.
    """

    def __init__(
        self,
        tracker: nano_tracker.NanoTrackORT,
        *,
        template_threshold: float = params.TEMPLATE_SIMILARITY_THRESHOLD,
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
        kalman_filter = self._require_kalman()
        now = perf_counter()
        elapsed = now - self._last_update_time if dt is None else float(dt)
        if not np.isfinite(elapsed) or elapsed < 0:
            raise ValueError("dt must be finite and >= 0")
        self._last_update_time = now

        # 1. Stabilize the search center using the estimated camera motion,
        #    if available, then predict the target's motion.
        self._prepare_search(frame, kalman_filter)

        # 2. Get NanoTrack's success flag, bounding box, and tracking score.
        nanotrack_result = self._tracker.update(frame, dt=elapsed)

        # 3. Correct the predicted center and size, or freeze size on rejection.
        filtered_bbox = self._update_motion(kalman_filter, nanotrack_result)

        # 4. Return the Kalman box with the visual success flag and score.
        return scoring.TrackingResult(
            success=nanotrack_result.success,
            bbox=filtered_bbox,
            score=nanotrack_result.score,
        )

    def _prepare_search(
        self, frame: np.ndarray, kalman_filter: kalman.OCSortKalmanFilter
    ) -> None:
        """Set NanoTrack's search window and advance the Kalman filter in place.

        NanoTrack searches the original frame around the previous target center
        after camera compensation. The Kalman prediction then adds the target's
        estimated motion for comparison with the visual measurement in update().
        """
        # 1. Estimate the previous-to-current homography from background points.
        # Exclude the previous target box so its motion does not drive the fit.
        transform, estimated = self._stabilizer.update_frame_motion(
            frame, kalman_filter.bbox
        )

        # 2. If the estimate is reliable, map the center into current-frame
        # pixels and update its covariance, keeping the box dimensions.
        # Otherwise, use the previous box as the search anchor.
        anchor = (
            kalman_filter.transform_position(transform)
            if estimated
            else kalman_filter.bbox
        )

        # 3. Set the search center and size before predicting target motion.
        self._tracker._set_bbox(anchor)

        # 4. Advance the filter one frame using its velocity estimate. The
        # prediction stays in the filter for the subsequent measurement update.
        kalman_filter.predict()

    def _update_motion(
        self,
        kalman_filter: kalman.OCSortKalmanFilter,
        nanotrack_result: scoring.TrackingResult,
    ) -> scoring.BBox:
        """Update the current-frame Kalman prediction using NanoTrack's candidate box.

        Accept the candidate when tracking succeeds and template similarity
        meets the threshold. After one or more prediction-only frames, also
        require the candidate's width and height to be within the allowed
        ratio of the last confirmed width and height. The low-template counter
        tracks consecutive missing or below-threshold similarities independently
        of tracking success and box size.

        On rejection, keep the predicted center, restore the size from before
        prediction, and clear the rate of area change. Count this as another
        prediction-only frame so the next candidate must pass the size check.

        On acceptance, correct the filter in place. The combined visual score
        controls how much weight the candidate receives. Lower scores increase
        measurement noise, with a score floor limiting that increase. Save the
        corrected size for future reacquisition checks and reset the count of
        prediction-only frames.

        Return the resulting box as (left, top, width, height) in pixels of
        the current frame.
        """
        # 1. Count consecutive frames with missing or below-threshold template
        # similarity. A passing match resets the count.
        similarity = nanotrack_result.score.template_similarity
        template_ok = (
            similarity is not None and similarity >= self.template_threshold
        )
        self._low_template_frames = (
            0 if template_ok else self._low_template_frames + 1
        )

        # 2. Require tracking success and a template match. After a prediction-only
        # frame, also check width and height against the last confirmed size.
        if (
            not nanotrack_result.success
            or not template_ok
            or (
                self.used_estimation
                and not self._has_plausible_size(nanotrack_result.bbox)
            )
        ):
            # 3. On rejection, keep the predicted center and the previous size.
            self._estimation_frames += 1
            return kalman_filter.hold(freeze_size=True)

        # 4. Fuse the accepted box with the prediction. A lower combined score
        # gives the measurement less weight. The floor caps the noise multiplier.
        filtered = kalman_filter.correct(
            nanotrack_result.bbox,
            area_noise_multiplier=params.VISUAL_AREA_NOISE_MULTIPLIER,
            recovery_area_ratio=params.RECOVERY_AREA_RATIO,
            measurement_noise_multiplier=1
            / max(nanotrack_result.score.combined_score, params.SCORE_FLOOR),
        )

        # 5. Save the filtered size for future reacquisition checks and reset
        # the count of prediction-only frames.
        self._last_confirmed_size = filtered[2:]
        self._estimation_frames = 0
        return filtered

    def _has_plausible_size(self, bbox: scoring.BBox) -> bool:
        """Check each candidate dimension against the last confirmed box."""
        limit = params.REACQUISITION_SIZE_RATIO
        return all(
            1 / limit <= candidate / confirmed <= limit
            for candidate, confirmed in zip(bbox[2:], self._last_confirmed_size)
        )

    def _require_kalman(self) -> kalman.OCSortKalmanFilter:
        if self._kalman is None:
            raise RuntimeError("Call init() before using the tracker")
        return self._kalman
