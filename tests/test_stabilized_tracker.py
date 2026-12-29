"""Tests for the stabilized NanoTrack and Kalman composition."""

import numpy as np

from nanotracker import (
    CameraStabilizer,
    StabilizedKalmanTracker,
    TrackingResult,
    TrackingScore,
)


class _FakeTracker:
    def __init__(
        self, template_similarity: float, success: bool = True
    ) -> None:
        self._template_similarity = template_similarity
        self._success = success
        self.combined_score = 0.85
        self.search_bboxes = []
        self.candidate_bbox = (20.0, 20.0, 10.0, 10.0)

    def init(self, _frame, bbox) -> None:
        self.initial_bbox = bbox

    def _set_bbox(self, bbox) -> None:
        self.search_bboxes.append(bbox)

    def update(self, _frame, *, dt, search_extent=None) -> TrackingResult:
        del dt
        self.search_extent = search_extent
        score = TrackingScore(
            classifier_confidence=0.9,
            reference_similarity=0.8,
            template_similarity=self._template_similarity,
            combined_score=self.combined_score,
            accepted=self._success,
            template_updated=False,
        )
        return TrackingResult(
            success=self._success,
            bbox=self.candidate_bbox,
            score=score,
        )


def test_low_template_score_switches_to_kalman_output() -> None:
    """The first low score displays the advancing Kalman estimate."""
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    base = _FakeTracker(template_similarity=0.49)
    tracker = StabilizedKalmanTracker(base)
    tracker.init(frame, (10.0, 10.0, 10.0, 10.0))

    result = tracker.update(frame, dt=1.0)

    assert result.bbox == (10.0, 10.0, 10.0, 10.0)
    assert tracker.used_estimation is True
    assert tracker.low_template_frames == 1
    assert base.search_bboxes == [base.initial_bbox]
    tracker.update(frame, dt=1.0)
    np.testing.assert_allclose(base.search_bboxes[-1], result.bbox)


def test_good_template_score_corrects_and_sets_next_capture_area() -> None:
    """A raw template cosine at 0.5 corrects the Kalman state."""
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    base = _FakeTracker(template_similarity=0.5)
    tracker = StabilizedKalmanTracker(base)
    tracker.init(frame, (10.0, 10.0, 10.0, 10.0))

    result = tracker.update(frame, dt=1.0)

    assert result.bbox[0] > 10.0
    assert tracker.used_estimation is False
    assert base.search_bboxes == [base.initial_bbox]
    tracker.update(frame, dt=1.0)
    np.testing.assert_allclose(base.search_bboxes[-1], result.bbox)


def test_failed_result_keeps_filtered_output_as_next_anchor() -> None:
    """A failed visual measurement retains the posterior as the next anchor."""
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    base = _FakeTracker(template_similarity=0.9, success=False)
    tracker = StabilizedKalmanTracker(base)
    tracker.init(frame, (10.0, 10.0, 10.0, 10.0))

    result = tracker.update(frame, dt=1.0)

    assert result.bbox == (10.0, 10.0, 10.0, 10.0)
    tracker.update(frame, dt=1.0)
    assert base.search_bboxes[-1] == result.bbox


class _TranslatingStabilizer(CameraStabilizer):
    def update_frame_motion(self, frame, previous_bbox=None):
        return np.array([[1, 0, 7], [0, 1, -2], [0, 0, 1]]), True


def test_camera_step_moves_search_and_prediction_once_per_frame() -> None:
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    base = _FakeTracker(template_similarity=0.0)
    tracker = StabilizedKalmanTracker(base, stabilizer=_TranslatingStabilizer())
    tracker.init(frame, (10, 10, 12, 24))

    for expected in [(17, 8, 12, 24), (24, 6, 12, 24)]:
        result = tracker.update(frame)
        np.testing.assert_allclose(base.search_bboxes[-1], expected)
        np.testing.assert_allclose(result.bbox, expected)


def test_reacquisition_rejects_oversized_box_then_filters_size() -> None:
    """Appearance confidence alone cannot restore an oversized box."""
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    base = _FakeTracker(template_similarity=0.4)
    tracker = StabilizedKalmanTracker(base)
    tracker.init(frame, (10.0, 10.0, 10.0, 10.0))
    tracker.update(frame, dt=1.0)

    base._template_similarity = 0.9
    base.candidate_bbox = (20.0, 20.0, 30.0, 10.0)
    rejected = tracker.update(frame, dt=1.0)

    assert tracker.used_estimation
    np.testing.assert_allclose(rejected.bbox[2:], (10.0, 10.0))

    base.candidate_bbox = (20.0, 20.0, 15.0, 12.0)
    reacquired = tracker.update(frame, dt=1.0)

    assert not tracker.used_estimation
    assert 10 < reacquired.bbox[2] < 15
    assert 10 < reacquired.bbox[3] < 12

    base._template_similarity = 0.4
    unobserved = tracker.update(frame, dt=1.0)

    np.testing.assert_allclose(unobserved.bbox[2:], reacquired.bbox[2:])


def test_score_controls_center_and_size_correction_on_reacquisition() -> None:
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    outputs = []
    for score in (0.2, 1.0):
        base = _FakeTracker(template_similarity=0.4)
        wrapper = StabilizedKalmanTracker(base)
        wrapper.init(frame, (10, 10, 10, 10))
        wrapper.update(frame)
        base._template_similarity = 0.9
        base.combined_score = score
        base.candidate_bbox = (20, 10, 15, 12)
        x, _, width, _ = wrapper.update(frame).bbox
        outputs.append((x + width / 2, width))
        assert not wrapper.used_estimation
    assert np.all(np.array(outputs[1]) > outputs[0])


def test_corner_extent_handles_perspective_and_repeated_roll():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    base = _FakeTracker(template_similarity=0.0)
    camera = CameraStabilizer()
    tracker = StabilizedKalmanTracker(base, stabilizer=camera)
    tracker.init(frame, (60, 90, 80, 20))
    angle = np.pi / 4
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    center = np.array([100.0, 100.0])
    roll = np.eye(3)
    roll[:2, :2] = rotation
    roll[:2, 2] = center - rotation @ center
    for matrix in [
        np.eye(3),
        roll,
        roll,
        np.array([[1, 0, 3], [0, 1, 4], [0.002, 0, 1]]),
    ]:
        previous = tracker.bbox
        camera.update_frame_motion = lambda *args: (matrix, True)
        tracker.update(frame)
        x, y, w, h = previous
        corners = (
            np.array(
                [[x, y, 1], [x + w, y, 1], [x + w, y + h, 1], [x, y + h, 1]]
            )
            @ matrix.T
        )
        projected = corners[:, :2] / corners[:, 2:]
        cx, cy = np.array(tracker.bbox[:2]) + np.array([w, h]) / 2
        np.testing.assert_allclose(
            base.search_extent, 2 * np.max(abs(projected - [cx, cy]), axis=0)
        )
        np.testing.assert_allclose(tracker.bbox[2:], [80, 20])
    # A valid center with corners on opposite sides of the projective horizon.
    horizon = np.array([[1, 0, 0], [0, 1, 0], [0.02, 0, -1.5]])
    camera.update_frame_motion = lambda *args: (horizon, True)
    tracker.update(frame)
    assert base.search_extent is None


def test_suspicious_shrink_updates_center_until_smaller_size_is_confirmed():
    frame = np.zeros((160, 160, 3), dtype=np.uint8)
    base = _FakeTracker(template_similarity=0.9)
    wrapper = StabilizedKalmanTracker(base)
    wrapper.init(frame, (25, 25, 40, 40))
    base.candidate_bbox = (50, 50, 29, 29)
    for _ in range(4):
        box = wrapper.update(frame).bbox
        np.testing.assert_allclose(box[2:], (40, 40))
        assert box[0] > 25 and not wrapper.used_estimation
    assert wrapper.update(frame).bbox[2] < 40
