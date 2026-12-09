"""Cover capture initialization and padded GStreamer frame mapping."""

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
import pytest

from nanotracker import video


def test_opencv_open_failure_releases_capture() -> None:
    capture = mock.Mock()
    capture.isOpened.return_value = False
    with mock.patch.object(cv2, "VideoCapture", return_value=capture):
        with pytest.raises(RuntimeError, match="Could not open video"):
            video.open_video(Path("missing.mp4"))
    capture.release.assert_called_once()


def test_mpp_frame_honors_stride_and_owns_pixels() -> None:
    data = bytearray(range(16))
    mapped = SimpleNamespace(data=data)
    buffer = mock.Mock()
    buffer.map.return_value = True, mapped
    sample = mock.Mock()
    sample.get_buffer.return_value = buffer
    capture = video.MppCapture.__new__(video.MppCapture)
    capture._gst = SimpleNamespace(SECOND=1, MapFlags=SimpleNamespace(READ=1))
    capture._video = mock.Mock()
    capture._video.VideoInfo.new_from_caps.return_value = SimpleNamespace(
        width=2, height=2, fps_n=30, fps_d=1
    )
    capture._video.buffer_get_video_meta.return_value = SimpleNamespace(
        offset=[1], stride=[8]
    )
    capture._sink = mock.Mock()
    capture._sink.emit.return_value = sample

    ok, frame = capture.read()
    data[:] = bytes(len(data))

    assert ok
    assert capture.get(cv2.CAP_PROP_FPS) == 30
    np.testing.assert_array_equal(
        frame, [[[1, 2, 3], [4, 5, 6]], [[9, 10, 11], [12, 13, 14]]]
    )
    buffer.unmap.assert_called_once_with(mapped)
