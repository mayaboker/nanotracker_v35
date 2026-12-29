"""Cover NanoTracker's target lifecycle and model contract."""

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import onnxruntime as ort
import pytest

import nanotracker

_MODELS = Path(__file__).resolve().parents[1] / "models"
_BACKBONE = str(_MODELS / "nanotrack_backbone_sim.onnx")
_HEAD = str(_MODELS / "nanotrack_head_sim.onnx")


def test_targets_share_sessions_but_keep_independent_state() -> None:
    """Refresh and reseed one target without changing the other target's state."""
    tracker = nanotracker.NanoTrackORT(
        _BACKBONE, _HEAD, template_update_mode="adaptive", template_fc_hz=2.0
    )
    frame = np.full((96, 128, 3), 100, dtype=np.uint8)
    tracker.init(frame, (12.0, 16.0, 30.0, 22.0))
    tracker.refresh_template(frame, dt=0.05)
    original = tracker.update(frame, dt=0.1)

    child = tracker.new_target()
    assert child.backbone is tracker.backbone
    assert child.head is tracker.head
    with pytest.raises(RuntimeError, match=r"Call init\(\)"):
        child.update(frame, dt=0.1)

    seed = (45.0, 40.0, 20.0, 10.0)
    child.reseed(frame, seed)
    assert child.bbox == (44.5, 39.5, 20.0, 10.0)
    assert tracker.bbox == original.bbox
    assert tracker.last_score == original.score

    child.update(frame, dt=0.1)
    child.reseed(frame, seed)
    with pytest.raises(RuntimeError, match=r"Call init\(\) and update\(\)"):
        _ = child.last_score
    assert tracker.last_score == original.score


def test_tracker_rejects_a_head_with_invalid_tensor_shape() -> None:
    """Fail during construction if the head's localization shape is wrong."""
    backbone = mock.Mock()
    backbone.get_inputs.return_value = [
        SimpleNamespace(
            name="image", type="tensor(float)", shape=(1, 3, 127, 127)
        )
    ]
    backbone.get_outputs.return_value = [
        SimpleNamespace(
            name="features", type="tensor(float)", shape=(1, 96, 8, 8)
        )
    ]
    head = mock.Mock()
    head.get_inputs.return_value = [
        SimpleNamespace(name="template", shape=(1, 96, 8, 8)),
        SimpleNamespace(name="search", shape=(1, 96, 16, 16)),
    ]
    head.get_outputs.return_value = [
        SimpleNamespace(name="classification", shape=(1, 2, 15, 15)),
        SimpleNamespace(name="localization", shape=(1, 4, 14, 14)),
    ]
    with mock.patch.object(
        ort, "InferenceSession", side_effect=[backbone, head]
    ):
        with pytest.raises(
            ValueError, match=r"tensor with shape \(1, 4, 15, 15\)"
        ):
            nanotracker.NanoTrackORT(_BACKBONE, _HEAD)


def test_corner_enlargement_and_decoding_use_the_same_pixel_scale():
    tracker = nanotracker.NanoTrackORT(_BACKBONE, _HEAD)
    geometry = tracker._geometry
    size = np.array([40., 20.])
    assert geometry.expanded_search_side(size, size, 640) is None
    assert geometry.expanded_search_side(size, np.array([300., 300.]), 640) is None
    source_side = geometry.expanded_search_side(size, np.array([80., 50.]), 640)
    assert source_side is not None
    # A peak one grid cell to the right, with a box equal to the true prior.
    logits = np.full((1, 2, 15, 15), -30.0)
    logits[:, 0] = 0
    logits[0, 1, 7, 8] = 30
    scale = 255 / source_side
    distances = np.empty((1, 4, 15, 15))
    distances[:] = np.tile(size / 2 * scale, 2)[None, :, None, None]
    bbox, _ = geometry.select_box(
        logits,
        distances,
        (480, 640, 3),
        np.array([160.0, 100.0]),
        size,
        source_side,
    )
    np.testing.assert_allclose(bbox, (140 + 16 / scale, 90, 40, 20), atol=1e-6)
