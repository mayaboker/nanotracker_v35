"""Image-level tests for pairwise projective camera compensation."""

import cv2
import numpy as np
import pytest

from nanotracker import CameraStabilizer


@pytest.mark.parametrize("pitch,roll", [(0, 0), (3, 0), (0, 5), (3, 5)])
def test_background_motion_projects_full_resolution_points(pitch, roll):
    height, width = 480, 640
    rng = np.random.default_rng(19)
    frame = rng.integers(0, 255, (height, width, 3), dtype=np.uint8)
    frame = cv2.GaussianBlur(frame, (5, 5), 1.3)
    intrinsic = np.array([[450, 0, 320], [0, 450, 240], [0, 0, 1]])
    rx, _ = cv2.Rodrigues(np.array([np.deg2rad(pitch), 0, 0]))
    rz, _ = cv2.Rodrigues(np.array([0, 0, np.deg2rad(roll)]))
    translation = np.array([[1, 0, 8], [0, 1, -4], [0, 0, 1]])
    truth = translation @ intrinsic @ rz @ rx @ np.linalg.inv(intrinsic)
    current = cv2.warpPerspective(frame, truth, (width, height))
    stabilizer = CameraStabilizer()
    stabilizer.update_frame_motion(frame)
    observed, estimated = stabilizer.update_frame_motion(
        current, (245, 150, 80, 90)
    )

    assert estimated
    probes = np.array([[[50.0, 70.0], [530.0, 400.0], [320.0, 240.0]]])
    np.testing.assert_allclose(
        cv2.perspectiveTransform(probes, observed),
        cv2.perspectiveTransform(probes, truth),
        atol=2,
    )


def test_target_only_texture_does_not_move_the_camera():
    first = np.zeros((160, 200, 3), np.uint8)
    rng = np.random.default_rng(5)
    first[40:110, 25:90] = rng.integers(0, 255, (70, 65, 3), dtype=np.uint8)
    second = np.roll(first, 8, axis=1)
    stabilizer = CameraStabilizer()
    stabilizer.update_frame_motion(first)
    matrix, estimated = stabilizer.update_frame_motion(second, (20, 35, 80, 85))
    assert not estimated
    np.testing.assert_array_equal(matrix, np.eye(3))


def test_accumulated_transform_maps_current_to_reference_and_survives_a_miss():
    rng = np.random.default_rng(20)
    frame = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
    probe = np.array([[[150.0, 90.0]]])
    stabilizer = CameraStabilizer()
    stabilizer.update_transform(frame)
    for step in (5, 10):
        shifted = np.roll(frame, step, axis=1)
        accumulated, ok = stabilizer.update_transform(shifted)
        assert ok
        np.testing.assert_allclose(
            cv2.perspectiveTransform(probe + [step, 0], accumulated),
            probe,
            atol=1.0,
        )
    reused, ok = stabilizer.update_transform(np.zeros_like(frame))
    assert not ok
    np.testing.assert_array_equal(reused, accumulated)


def test_projective_steps_follow_a_large_combined_maneuver():
    """Reference landmarks remain aligned through 18° pitch and 24° roll."""
    height, width = 480, 640
    rng = np.random.default_rng(42)
    frame = rng.integers(0, 255, (height, width, 3), dtype=np.uint8)
    frame = cv2.GaussianBlur(frame, (5, 5), 1.3)
    intrinsic = np.array([[450, 0, 320], [0, 450, 240], [0, 0, 1]])
    reference = np.array([[[180.0, 280.0], [480.0, 360.0]]])
    estimated_points = reference.copy()
    stabilizer = CameraStabilizer()
    stabilizer.update_frame_motion(frame)
    for step in range(1, 7):
        pitch, _ = cv2.Rodrigues(np.deg2rad([3.0 * step, 0, 0]))
        roll, _ = cv2.Rodrigues(np.deg2rad([0, 0, 4.0 * step]))
        truth = intrinsic @ roll @ pitch @ np.linalg.inv(intrinsic)
        current = cv2.warpPerspective(frame, truth, (width, height))
        observed, ok = stabilizer.update_frame_motion(current)
        assert ok
        estimated_points = cv2.perspectiveTransform(estimated_points, observed)
        np.testing.assert_allclose(
            estimated_points, cv2.perspectiveTransform(reference, truth), atol=3
        )
