"""Tests for the stabilized NanoTrack and Kalman composition."""

from unittest import mock

import numpy as np
import pytest

from nanotracker import StabilizedKalmanTracker, TrackingResult, TrackingScore


class _FakeTracker:
    def __init__(self, template_similarity: float, success: bool = True) -> None:
        self._template_similarity = template_similarity
        self._success = success
        self.search_bboxes = []
        self.candidate_bbox = (20.0, 20.0, 10.0, 10.0)

    def init(self, _frame, bbox) -> None:
        self.initial_bbox = bbox

    def _set_bbox(self, bbox) -> None:
        self.search_bboxes.append(bbox)

    def diagnose(self, frame, *, dt) -> TrackingResult:
        return self.update(frame, dt=dt)

    def update(self, _frame, *, dt) -> TrackingResult:
        del dt
        score = TrackingScore(
            classifier_confidence=0.9,
            reference_similarity=0.8,
            template_similarity=self._template_similarity,
            combined_score=0.85,
            accepted=True,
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
    assert not base.search_bboxes


def test_good_template_score_corrects_and_sets_next_capture_area() -> None:
    """A raw template cosine at 0.5 corrects the Kalman state."""
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    base = _FakeTracker(template_similarity=0.5)
    tracker = StabilizedKalmanTracker(base)
    tracker.init(frame, (10.0, 10.0, 10.0, 10.0))

    result = tracker.update(frame, dt=1.0)

    assert result.bbox[0] > 10.0
    assert tracker.used_estimation is False
    assert not base.search_bboxes


def test_failed_result_uses_prediction_for_next_capture_area() -> None:
    """A failed NanoTrack result switches the next search to prediction."""
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    base = _FakeTracker(template_similarity=0.9, success=False)
    tracker = StabilizedKalmanTracker(base)
    tracker.init(frame, (10.0, 10.0, 10.0, 10.0))

    result = tracker.update(frame, dt=1.0)

    assert result.bbox == (10.0, 10.0, 10.0, 10.0)
    tracker.update(frame, dt=1.0)
    assert base.search_bboxes[-1] == result.bbox


class _RotatingStabilizer:
    def update_transform(self, _frame):
        angle = np.pi / 4
        cosine, sine = np.cos(angle), np.sin(angle)
        return np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]]), True


def test_stabilization_preserves_box_dimensions() -> None:
    """A camera rotation changes the tracked center coordinates only."""
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    base = _FakeTracker(template_similarity=0.9)
    base.candidate_bbox = (10.0, 10.0, 12.0, 24.0)
    tracker = StabilizedKalmanTracker(base, stabilizer=_RotatingStabilizer())
    tracker.init(frame, base.candidate_bbox)

    result = tracker.update(frame, dt=1.0)
    np.testing.assert_allclose(result.bbox, base.candidate_bbox)


def test_reacquisition_rejects_oversized_box_then_resets_size() -> None:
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
    np.testing.assert_allclose(reacquired.bbox[2:], (15.0, 12.0))

    base._template_similarity = 0.4
    unobserved = tracker.update(frame, dt=1.0)

    np.testing.assert_allclose(unobserved.bbox[2:], (15.0, 12.0))


def test_filtered_size_guides_search_after_extended_loss() -> None:
    """Use the filtered dimensions around the latest NanoTrack center."""
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    base = _FakeTracker(template_similarity=0.4)
    tracker = StabilizedKalmanTracker(base)
    tracker.init(frame, (10.0, 10.0, 10.0, 10.0))
    for _ in range(15):
        tracker.update(frame, dt=1.0)

    base._template_similarity = 0.9
    tracker.update(frame, dt=1.0)
    base.candidate_bbox = (30.0, 30.0, 20.0, 20.0)
    corrected = tracker.update(frame, dt=1.0)

    x, y, width, height = base.search_bboxes[-1]
    np.testing.assert_allclose((width, height), corrected.bbox[2:])
    np.testing.assert_allclose((x + width / 2, y + height / 2), (40, 40))


@pytest.mark.parametrize("policy", ["skip", "diagnostic", "use"])
def test_stabilization_failure_policy(policy) -> None:
    """Only use commits a candidate when the camera transform is reused."""
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    base = _FakeTracker(template_similarity=0.9)
    stabilizer = mock.Mock()
    stabilizer.update_transform.side_effect = [
        (np.eye(3), False),
        (np.eye(3), False),
        (np.eye(3), False),
        (np.eye(3), True),
    ]
    tracker = StabilizedKalmanTracker(
        base, stabilizer=stabilizer, stabilization_failure=policy
    )
    seed = (10.0, 10.0, 10.0, 10.0)
    tracker.init(frame, seed)
    motion = tracker._kalman
    candidate = base.diagnose(frame, dt=1)
    with (
        mock.patch.object(base, "update", wraps=base.update) as update,
        mock.patch.object(base, "diagnose", return_value=candidate) as diagnostic,
        mock.patch.object(motion, "predict", wraps=motion.predict) as predict,
        mock.patch.object(motion, "correct", wraps=motion.correct) as correct,
    ):
        result = tracker.update(frame, dt=1)
        assert predict.call_count == 1
        assert correct.call_count == (policy == "use")
        assert update.call_count == (policy == "use")
        assert diagnostic.call_count == (policy == "diagnostic")

    tracker.update(frame, dt=1)
    assert (tracker.diagnostic_result is not None) == (policy == "diagnostic")
    assert tracker.used_estimation == (policy != "use")
    if policy != "use":
        assert result.bbox == seed
        assert not base.search_bboxes
        base._template_similarity = 0.4

    tracker.update(frame, dt=1)
    assert tracker.stabilization_succeeded
    assert tracker.diagnostic_result is None
    assert tracker.used_estimation == (policy != "use")
    if policy != "use":
        assert base.search_bboxes[-1] == seed


def test_loss_timeout_counts_consecutive_prediction_time() -> None:
    """An accepted update resets the timeout even after several estimates."""
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    base = _FakeTracker(template_similarity=0.4)
    tracker = StabilizedKalmanTracker(base, loss_timeout=1.0)
    tracker.init(frame, (10.0, 10.0, 10.0, 10.0))

    tracker.update(frame, dt=0.75)
    assert not tracker.lost

    base._template_similarity = 0.9
    tracker.update(frame, dt=0.25)
    assert not tracker.used_estimation

    base._template_similarity = 0.4
    tracker.update(frame, dt=0.75)
    assert not tracker.lost
    result = tracker.update(frame, dt=0.25)
    assert result.bbox == tracker.bbox
    assert tracker.lost
    with pytest.raises(RuntimeError, match="Target lost"):
        tracker.update(frame, dt=0.25)

    tracker.init(frame, (10.0, 10.0, 10.0, 10.0))
    assert not tracker.lost


@pytest.mark.parametrize("timeout", [0.0, -1.0, float("inf"), float("nan")])
def test_loss_timeout_rejects_invalid_values(timeout: float) -> None:
    """A configured timeout must be positive and finite."""
    with pytest.raises(ValueError, match="loss_timeout"):
        StabilizedKalmanTracker(_FakeTracker(0.4), loss_timeout=timeout)
