"""Image crops and box geometry for NanoTrack."""

from collections.abc import Sequence

import cv2
import numpy as np

from nanotracker import scoring


class NanoTrackGeometry:
    """Prepare model crops and select boxes using NanoTrack's spatial priors."""

    def __init__(
        self,
        *,
        template_size: int,
        search_size: int,
        score_size: int,
        stride: int,
        context: float,
        penalty_k: float,
        window_influence: float,
        learning_rate: float,
    ) -> None:
        self._template_size = template_size
        self._search_size = search_size
        self._context = context
        self._penalty_k = penalty_k
        self._window_influence = window_influence
        self._learning_rate = learning_rate
        axis = (np.arange(score_size) - score_size // 2) * stride
        x_axis, y_axis = np.meshgrid(axis, axis)
        self._points = np.stack(
            (x_axis.ravel(), y_axis.ravel()), axis=1
        ).astype(np.float32)
        self._window = np.outer(
            np.hanning(score_size), np.hanning(score_size)
        ).ravel()

    def select_box(
        self,
        classification: np.ndarray,
        localization: np.ndarray,
        frame_shape: tuple[int, ...],
        center: np.ndarray,
        size: np.ndarray,
        source_side: int | None = None,
    ) -> tuple[scoring.BBox, float]:
        """Rank candidates and return the selected box and confidence."""
        logits = classification[0].reshape(2, -1)
        exps = np.exp(logits - logits.max(axis=0))
        scores = exps[1] / exps.sum(axis=0)
        left, top, right, bottom = localization[0].reshape(4, -1)
        x1 = self._points[:, 0] - left
        y1 = self._points[:, 1] - top
        x2 = self._points[:, 0] + right
        y2 = self._points[:, 1] + bottom
        boxes = np.stack(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))

        scale = self._template_size / self._context_side(size)
        if source_side is not None:
            scale = self._search_size / source_side
        scale_penalty = _change(
            _size_score(boxes[2], boxes[3]) / _size_score(*(size * scale))
        )
        ratio_penalty = _change((size[0] / size[1]) / (boxes[2] / boxes[3]))
        penalty = np.exp(-(ratio_penalty * scale_penalty - 1) * self._penalty_k)
        ranked = (
            penalty * scores * (1 - self._window_influence)
            + self._window * self._window_influence
        )
        best = int(np.argmax(ranked))
        selected = boxes[:, best] / scale
        learning_rate = penalty[best] * scores[best] * self._learning_rate
        center = center + selected[:2]
        size = size * (1 - learning_rate) + selected[2:] * learning_rate
        boundary = np.array(frame_shape[1::-1])
        center = np.clip(center, 0, boundary)
        size = np.maximum(10, np.minimum(size, boundary))
        return to_bbox(center, size), float(scores[best])

    def expanded_search_side(
        self, size: np.ndarray, extent: np.ndarray | None, limit: int
    ) -> int | None:
        """Return a larger source crop only when projected corners require it."""
        if extent is None:
            return None
        extent = np.asarray(extent, dtype=np.float64)
        if (
            extent.shape != (2,)
            or not np.isfinite(extent).all()
            or np.any(extent <= 0)
        ):
            return None
        if max(extent) > limit:
            return None
        side = self._search_side(extent)
        if self._search_side(size) < side <= limit:
            return side
        return None

    def _search_side(self, size: np.ndarray) -> int:
        side = (
            self._context_side(size) * self._search_size / self._template_size
        )
        return max(1, round(side))

    def crop(
        self,
        frame: np.ndarray,
        center: np.ndarray,
        size: np.ndarray,
        channel_average: np.ndarray,
        *,
        search: bool = False,
        source_side: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the model tensor and pixels for a template or search crop."""
        model_size = self._search_size if search else self._template_size
        if search:
            side = source_side or self._search_side(size)
        else:
            side = max(1, round(self._context_side(size)))
        x, y = np.floor(center - (side + 1) / 2 + 0.5).astype(int)
        frame_height, frame_width = frame.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(frame_width, x + side), min(frame_height, y + side)
        if (
            x >= 0
            and y >= 0
            and x + side <= frame_width
            and y + side <= frame_height
        ):
            patch = frame[y : y + side, x : x + side]
        else:
            patch = np.empty((side, side, 3), np.uint8)
            patch[:] = channel_average
            if x1 > x0 and y1 > y0:
                patch[y0 - y : y1 - y, x0 - x : x1 - x] = frame[y0:y1, x0:x1]
        if side != model_size:
            patch = cv2.resize(
                patch, (model_size, model_size), interpolation=cv2.INTER_LINEAR
            )
        tensor = np.ascontiguousarray(
            patch.transpose(2, 0, 1)[None], dtype=np.float32
        )
        return tensor, patch

    def _context_side(self, size: np.ndarray) -> np.float64:
        return np.sqrt(np.prod(size + self._context * size.sum()))


def seed_geometry(
    bbox: Sequence[float], frame_shape: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Validate the seed box and return the initial crop center and size."""
    box = np.asarray(bbox, dtype=np.float64)
    if box.shape != (4,) or not np.isfinite(box).all():
        raise ValueError("bbox must contain four finite xywh values")
    x, y, width, height = box
    frame_height, frame_width = frame_shape[:2]
    if (
        width < 1
        or height < 1
        or width > frame_width
        or height > frame_height
        or x + width <= 0
        or y + height <= 0
        or x >= frame_width
        or y >= frame_height
    ):
        raise ValueError(
            "bbox must overlap the frame and have positive dimensions"
        )
    return np.array([x + (width - 1) / 2, y + (height - 1) / 2]), np.array(
        [width, height]
    )


def to_bbox(center: np.ndarray, size: np.ndarray) -> scoring.BBox:
    """Convert the tracker center and size to pixel xywh coordinates."""
    x, y = center - size / 2
    width, height = size
    return float(x), float(y), float(width), float(height)


def validate_frame(frame: np.ndarray) -> None:
    """Require a BGR uint8 image with both sides at least ten pixels."""
    if (
        not isinstance(frame, np.ndarray)
        or frame.dtype != np.uint8
        or frame.ndim != 3
        or frame.shape[2] != 3
        or min(frame.shape[:2]) < 10
    ):
        raise ValueError("frame must be a uint8 BGR image at least 10x10")


def _change(values: np.ndarray) -> np.ndarray:
    return np.maximum(values, 1.0 / values)


def _size_score(width: np.ndarray, height: np.ndarray) -> np.ndarray:
    padding = (width + height) * 0.5
    return np.sqrt((width + padding) * (height + padding))
