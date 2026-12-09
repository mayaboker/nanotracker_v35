"""Tests for the OC-SORT-style single-box Kalman estimator."""

import importlib.util
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pytest

from nanotracker import CameraStabilizer, OCSortKalmanFilter


_SCRIPT_PATH = Path(__file__).parents[1] / "scripts" / "kalman_car1.py"
_SPEC = importlib.util.spec_from_file_location("kalman_car1", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_SCRIPT = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_SCRIPT)
bbox_iou = _SCRIPT.bbox_iou
bbox_corners_for_display = _SCRIPT.bbox_corners_for_display
measurement_for_frame = _SCRIPT.measurement_for_frame


def test_kalman_uses_seven_state_values() -> None:
    """The state contains four observed values and three velocities."""
    kalman = OCSortKalmanFilter((10.0, 20.0, 30.0, 40.0))

    assert kalman.state.shape == (7,)
    np.testing.assert_allclose(kalman.state[:4], (25.0, 40.0, 1200.0, 0.75))


def test_prediction_and_correction_remain_finite() -> None:
    """Prediction-only and corrected states produce valid boxes."""
    kalman = OCSortKalmanFilter((10.0, 20.0, 30.0, 40.0))

    predicted = kalman.predict()
    corrected = kalman.correct((14.0, 20.0, 30.0, 40.0))

    assert np.isfinite(predicted).all()
    assert np.isfinite(corrected).all()
    assert corrected[0] > predicted[0]


def test_hold_preserves_prediction_and_velocity() -> None:
    """A skipped correction retains predicted motion for later frames."""
    kalman = OCSortKalmanFilter((10.0, 20.0, 30.0, 40.0))
    kalman.predict()
    kalman.correct((14.0, 20.0, 30.0, 40.0))
    state_before = kalman.state
    predicted = kalman.predict()
    predicted_state = kalman.state
    held = kalman.hold()

    np.testing.assert_allclose(held, predicted)
    np.testing.assert_allclose(kalman.state, predicted_state)
    assert np.any(state_before[4:] != 0.0)


@pytest.mark.parametrize("bbox", [(0.0, 0.0, 0.0, 4.0), (0.0, 0.0, 4.0, -1.0)])
def test_kalman_rejects_nonpositive_boxes(bbox: tuple[float, ...]) -> None:
    """A box must have positive dimensions."""
    with pytest.raises(ValueError, match="positive"):
        OCSortKalmanFilter(bbox)


def test_missing_or_outside_measurement_is_skipped() -> None:
    """Missing and fully outside annotations do not become measurements."""
    shape = (100, 120, 3)
    assert measurement_for_frame(None, shape) is None
    assert measurement_for_frame(
        {"x": "130", "y": "20", "width": "10", "height": "10"}, shape
    ) is None
    assert measurement_for_frame(
        {"x": "-5", "y": "20", "width": "10", "height": "10"}, shape
    ) == (-5.0, 20.0, 10.0, 10.0)


def test_bbox_iou() -> None:
    """IoU handles identical, disjoint, and partially overlapping boxes."""
    assert bbox_iou((0.0, 0.0, 10.0, 10.0), (0.0, 0.0, 10.0, 10.0)) == 1.0
    assert bbox_iou((0.0, 0.0, 10.0, 10.0), (20.0, 20.0, 10.0, 10.0)) == 0.0
    assert bbox_iou((0.0, 0.0, 10.0, 10.0), (5.0, 0.0, 10.0, 10.0)) == pytest.approx(1 / 3)


def test_outside_bbox_is_clamped_to_the_display_edge() -> None:
    """An off-screen estimate remains visible as an edge trace."""
    corners, clipped = bbox_corners_for_display(
        (-30.0, 20.0, 10.0, 20.0), (100, 120, 3)
    )

    assert corners == (0, 20, 0, 40)
    assert clipped is True


def test_stabilizer_initializes_in_reference_coordinates() -> None:
    """The first frame uses identity camera compensation."""
    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    stabilizer = CameraStabilizer()

    stabilized, homography, estimated = stabilizer.stabilize(frame)

    assert stabilized.shape == frame.shape
    assert estimated is False
    np.testing.assert_allclose(homography, np.eye(3))
    assert CameraStabilizer.transform_bbox(
        (10.0, 20.0, 30.0, 40.0), homography
    ) == (10.0, 20.0, 30.0, 40.0)


def test_kalman_demo_advances_past_initial_frame(monkeypatch) -> None:
    """The playback loop must not redraw frame one indefinitely."""
    frame_ids: list[int] = []
    wait_calls = 0

    def draw(_frame, _bbox, *, frame_id, **_kwargs):
        frame_ids.append(frame_id)

    def wait_key(_delay: int) -> int:
        nonlocal wait_calls
        wait_calls += 1
        return 27 if wait_calls >= 3 else -1

    monkeypatch.setattr(_SCRIPT, "draw_result", draw)
    monkeypatch.setattr(_SCRIPT.cv2, "imshow", lambda *_args: None)
    monkeypatch.setattr(_SCRIPT.cv2, "waitKey", wait_key)
    monkeypatch.setattr(_SCRIPT.cv2, "destroyAllWindows", lambda: None)

    _SCRIPT.play("30")

    assert frame_ids == [1, 2, 3]


def test_freezing_size_keeps_center_motion_and_stops_area_growth() -> None:
    """Prediction during loss retains the size from the last correction."""
    kalman = OCSortKalmanFilter((10.0, 10.0, 20.0, 20.0))
    kalman.predict()
    confirmed = kalman.correct((20.0, 20.0, 30.0, 30.0))
    predicted = kalman.predict()
    assert predicted[2] > confirmed[2]

    held = kalman.hold(freeze_size=True)

    np.testing.assert_allclose(held[2:], confirmed[2:])
    np.testing.assert_allclose(
        (held[0] + held[2] / 2, held[1] + held[3] / 2),
        (predicted[0] + predicted[2] / 2, predicted[1] + predicted[3] / 2),
    )
    np.testing.assert_allclose(kalman.predict()[2:], confirmed[2:])


def test_stabilizer_reuses_inliers_and_refreshes_after_failure() -> None:
    """Reuse avoids corner detection until feature tracking fails."""
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, (360, 640, 3), dtype=np.uint8)
    stabilizer = CameraStabilizer(reuse_features=True)
    stabilizer.update_transform(frame)

    with mock.patch.object(
        cv2, "goodFeaturesToTrack", wraps=cv2.goodFeaturesToTrack
    ) as detect:
        _, estimated = stabilizer.update_transform(frame)
        assert estimated
        assert not stabilizer.used_cached_features
        _, estimated = stabilizer.update_transform(frame)
        assert estimated
        assert stabilizer.used_cached_features
        assert detect.call_count == 1

        with mock.patch.object(
            cv2, "calcOpticalFlowPyrLK", return_value=(None, None, None)
        ):
            _, estimated = stabilizer.update_transform(frame)
        assert not estimated

        _, estimated = stabilizer.update_transform(frame)
        assert estimated
        assert not stabilizer.used_cached_features
        assert detect.call_count == 2
