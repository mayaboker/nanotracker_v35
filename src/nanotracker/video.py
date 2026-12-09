"""OpenCV and Rockchip video capture backends."""

from pathlib import Path
from typing import Protocol

import cv2
import numpy as np


class VideoCapture(Protocol):
    """Capture operations used by the player and benchmark."""

    def read(self) -> tuple[bool, np.ndarray | None]: ...
    def get(self, property_id: int) -> float: ...
    def release(self) -> None: ...


def open_video(path: Path, backend: str = "opencv") -> VideoCapture:
    """Open a video using the explicitly selected decoder."""
    if backend == "opencv":
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Could not open video: {path}")
        return capture
    if backend not in ("mpp", "mpp-rga"):
        raise ValueError(f"Unknown video backend: {backend}")
    return MppCapture(path, use_rga=backend == "mpp-rga")


class MppCapture:
    """Decode H.264 MP4 with MPP and expose BGR frames through appsink."""

    def __init__(self, path: Path, *, use_rga: bool) -> None:
        try:
            import gi

            gi.require_version("Gst", "1.0")
            gi.require_version("GstVideo", "1.0")
            from gi.repository import Gst, GstVideo
        except (ImportError, ValueError) as error:
            raise RuntimeError(
                "MPP capture requires PyGObject and the Gst/GstVideo typelibs"
            ) from error

        Gst.init(None)
        self._gst = Gst
        self._video = GstVideo
        self._fps = 0.0
        # The Rockchip decoder uses RGA when BGR output is requested.
        converter = (
            "mppvideodec format=BGR"
            if use_rga
            else "mppvideodec ! video/x-raw,format=NV12 ! videoconvert"
        )
        factories = ["filesrc", "qtdemux", "h264parse", "mppvideodec", "appsink"]
        if not use_rga:
            factories.append("videoconvert")
        missing = [
            name for name in factories if Gst.ElementFactory.find(name) is None
        ]
        if missing:
            raise RuntimeError(f"Missing GStreamer elements: {', '.join(missing)}")
        self._pipeline = Gst.parse_launch(
            f"filesrc name=source ! qtdemux ! h264parse ! {converter} ! "
            "video/x-raw,format=BGR ! appsink name=frames sync=false "
            "max-buffers=2 drop=false"
        )
        self._pipeline.get_by_name("source").set_property("location", str(path))
        self._sink = self._pipeline.get_by_name("frames")
        if (
            self._pipeline.set_state(Gst.State.PLAYING)
            == Gst.StateChangeReturn.FAILURE
        ):
            self.release()
            raise RuntimeError(f"Could not start MPP capture for {path}")

    def get(self, property_id: int) -> float:
        """Return the source frame rate after the first successful read."""
        return self._fps if property_id == cv2.CAP_PROP_FPS else 0.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Receive one frame, preserving row strides and GStreamer ownership."""
        gst = self._gst
        sample = self._sink.emit("try-pull-sample", 10 * gst.SECOND)
        if sample is None:
            message = self._pipeline.get_bus().pop_filtered(
                gst.MessageType.ERROR
            )
            if message is not None:
                error, _ = message.parse_error()
                raise RuntimeError(f"MPP decode failed: {error.message}")
            if self._sink.get_property("eos"):
                return False, None
            raise RuntimeError("Timed out waiting for an MPP frame")
        info = self._video.VideoInfo.new_from_caps(sample.get_caps())
        self._fps = info.fps_n / info.fps_d
        buffer = sample.get_buffer()
        meta = self._video.buffer_get_video_meta(buffer)
        stride = meta.stride[0] if meta else info.stride[0]
        offset = meta.offset[0] if meta else info.offset[0]
        ok, mapping = buffer.map(gst.MapFlags.READ)
        if not ok:
            raise RuntimeError("Could not map decoded BGR frame")
        try:
            frame = np.ndarray(
                (info.height, info.width, 3),
                dtype=np.uint8,
                buffer=mapping.data,
                offset=offset,
                strides=(stride, 3, 1),
            ).copy()
        finally:
            buffer.unmap(mapping)
        return True, frame

    def release(self) -> None:
        """Stop decoding and release GStreamer buffers."""
        self._pipeline.set_state(self._gst.State.NULL)
