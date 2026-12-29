"""NanoTrack V3 ONNX tracker with optional appearance scoring."""

from __future__ import annotations

from copy import copy
from time import perf_counter
from typing import Sequence, TYPE_CHECKING

import cv2
import numpy as np

from nanotracker import _parameters as params
from nanotracker import _appearance, _geometry, _inference, scoring
from nanotracker._parameters import TemplateUpdateMode

if TYPE_CHECKING:
    import onnxruntime as ort


class NanoTrackORT:
    """Track one target with NanoTrack V3 ONNX models.

    Args:
        backbone_path: Path to the simplified NanoTrack backbone model.
        head_path: Path to the simplified NanoTrack head model.
        providers: ONNX Runtime execution providers.
        threads: ONNX Runtime CPU intra-op thread count.
        confidence_threshold: Minimum classifier confidence for success.
        appearance_scoring: Whether to calculate cosine appearance scores.
        appearance_weight: Weight of appearance confidence in the combined score.
        appearance_threshold: Minimum appearance confidence for success.
        template_update_mode: Template adaptation policy. Defaults to adaptive.
        template_update_threshold: Minimum appearance confidence for adaptation.
        template_update_rate: Exponential update rate for the adaptive embedding.
        template_fc_hz: Pixel-template low-pass cutoff, or zero to bypass it.
    """

    TEMPLATE_SIZE = params.TEMPLATE_SIZE
    SEARCH_SIZE = params.SEARCH_SIZE
    SCORE_SIZE = params.SCORE_SIZE
    STRIDE = params.STRIDE
    CONTEXT = params.CONTEXT
    PENALTY_K = params.PENALTY_K
    WINDOW_INFLUENCE = params.WINDOW_INFLUENCE
    LR = params.SIZE_LEARNING_RATE

    def __init__(
        self,
        backbone_path: str = params.BACKBONE_PATH,
        head_path: str = params.HEAD_PATH,
        *,
        providers: Sequence[str] | None = None,
        threads: int = params.INFERENCE_THREADS,
        confidence_threshold: float = params.CONFIDENCE_THRESHOLD,
        appearance_scoring: bool = params.APPEARANCE_SCORING,
        appearance_weight: float = params.APPEARANCE_WEIGHT,
        appearance_threshold: float = params.APPEARANCE_THRESHOLD,
        template_update_mode: TemplateUpdateMode | str = params.TEMPLATE_UPDATE_MODE,
        template_update_threshold: float = params.TEMPLATE_UPDATE_THRESHOLD,
        template_update_rate: float = params.TEMPLATE_UPDATE_RATE,
        template_fc_hz: float = params.TEMPLATE_CUTOFF_HZ,
    ) -> None:
        self._validate_options(
            threads,
            confidence_threshold,
            appearance_weight,
            appearance_threshold,
            template_update_threshold,
            template_update_rate,
        )
        self.template_update_mode = template_update_mode
        self._models = _inference.NanoTrackModels(
            backbone_path, head_path, providers=providers, threads=threads
        )

        self.confidence_threshold = confidence_threshold
        self.appearance_scoring = bool(appearance_scoring)
        self.appearance_weight = appearance_weight
        self.appearance_threshold = appearance_threshold
        self.template_update_threshold = template_update_threshold
        self.template_update_rate = template_update_rate
        self.template_fc_hz = template_fc_hz

        self._geometry = _geometry.NanoTrackGeometry(
            template_size=self.TEMPLATE_SIZE,
            search_size=self.SEARCH_SIZE,
            score_size=self.SCORE_SIZE,
            stride=self.STRIDE,
            context=self.CONTEXT,
            penalty_k=self.PENALTY_K,
            window_influence=self.WINDOW_INFLUENCE,
            learning_rate=self.LR,
        )
        self._reset_state()

    # region Properties

    @property
    def backbone(self) -> ort.InferenceSession:
        """Return this target's ONNX backbone session."""
        return self._models.backbone

    @backbone.setter
    def backbone(self, session: ort.InferenceSession) -> None:
        self._models.backbone = session

    @property
    def head(self) -> ort.InferenceSession:
        """Return this target's ONNX tracking head session."""
        return self._models.head

    @head.setter
    def head(self, session: ort.InferenceSession) -> None:
        self._models.head = session

    @property
    def template_update_mode(self) -> TemplateUpdateMode:
        """Return the policy for automatic template updates."""
        return self._template_update_mode

    @template_update_mode.setter
    def template_update_mode(self, mode: TemplateUpdateMode | str) -> None:
        self._template_update_mode = TemplateUpdateMode(mode)

    @property
    def template_fc_hz(self) -> float:
        """Return the pixel-template low-pass cutoff in hertz."""
        return self._template_fc_hz

    @template_fc_hz.setter
    def template_fc_hz(self, value: float) -> None:
        value = float(value)
        if not np.isfinite(value) or value < 0:
            raise ValueError("template_fc_hz must be finite and >= 0")
        self._template_fc_hz = value

    @property
    def appearance_enabled(self) -> bool:
        """Return whether appearance scoring is enabled."""
        return self.appearance_scoring

    @property
    def last_score(self) -> scoring.TrackingScore:
        """Return the score from the latest update."""
        if self._last_score is None:
            raise RuntimeError("Call init() and update() first")
        return self._last_score

    @property
    def bbox(self) -> scoring.BBox:
        """Return the current xywh bounding box."""
        self._require_initialized()
        return _geometry.to_bbox(self._center, self._size)

    # endregion

    def new_target(self) -> "NanoTrackORT":
        """Create an independent target sharing the ONNX sessions."""
        target = copy(self)
        target._models = copy(self._models)
        target._reset_state()
        return target

    def init(self, frame: np.ndarray, bbox: Sequence[float]) -> None:
        """Initialize geometry and the reference appearance template."""
        _geometry.validate_frame(frame)
        center, size = _geometry.seed_geometry(bbox, frame.shape)
        channel_average = np.asarray(cv2.mean(frame)[:3])
        crop, _ = self._geometry.crop(frame, center, size, channel_average)
        appearance = _appearance.AppearanceTemplates(
            crop, self._models.features(crop)
        )
        self._center = center
        self._size = size
        self._channel_average = channel_average
        self._appearance = appearance
        now = perf_counter()
        self._last_update_time = now
        self._last_template_time = now
        self._last_score = None

    def reseed(self, frame: np.ndarray, bbox: Sequence[float]) -> None:
        """Replace geometry, reference embedding, and adaptive template."""
        self.init(frame, bbox)

    def refresh_template(
        self, frame: np.ndarray, *, dt: float | None = None
    ) -> None:
        """Refresh the adaptive template at the current target geometry."""
        appearance = self._require_initialized()
        _geometry.validate_frame(frame)
        now = perf_counter()
        elapsed = now - self._last_template_time if dt is None else float(dt)
        if not np.isfinite(elapsed) or elapsed < 0:
            raise ValueError("dt must be finite and >= 0")
        crop, _ = self._geometry.crop(
            frame, self._center, self._size, self._channel_average
        )
        appearance.refresh(
            crop,
            self._models.features,
            elapsed=elapsed,
            cutoff_hz=self.template_fc_hz,
        )
        self._channel_average = np.asarray(cv2.mean(frame)[:3])
        self._last_template_time = now

    def update(
        self, frame: np.ndarray, *, dt: float | None = None
    ) -> scoring.TrackingResult:
        """Run the documented per-frame tracking flow.

        The loop prepares a search crop, runs the ONNX models, selects a
        candidate box, optionally checks and adapts appearance, then applies
        confidence thresholds to build the public result. A malformed model
        output stops at the validation branch and returns the previous box.
        """
        # 1. Crop the supplied frame around the current search center. The
        # stabilized tracker sets this center before calling update().
        appearance, search_crop, now = self._prepare_frame(frame, dt)

        # 2. Match the search crop against the template to score candidate
        # locations and predict their box dimensions.
        prediction = self._inference(search_crop, appearance)
        if prediction is None:
            # Invalid model output leaves the current box in place.
            return self._failed_result()

        # 3. Rank the candidates and store the selected center and size
        # in frame coordinates for appearance scoring and the next search.
        classification, localization = prediction
        bbox, classifier_confidence = self._bbox_selection(
            classification, localization, frame.shape
        )

        # 4. If appearance scoring is enabled, compare the selected crop with
        # the reference and template. Adaptive mode can also update the template.
        appearance_scores = self._check_appearance(
            frame, appearance, classifier_confidence, now
        )

        # 5. Apply the enabled confidence thresholds and return a TrackingResult
        # containing the success flag, selected box, and tracking score.
        return self._build_result(classifier_confidence, appearance_scores)

    # region Private helpers

    def _prepare_frame(
        self, frame: np.ndarray, dt: float | None
    ) -> tuple[_appearance.AppearanceTemplates, np.ndarray, float]:
        """Validate timing and crop the search area around the last box."""
        appearance = self._require_initialized()
        _geometry.validate_frame(frame)
        now = perf_counter()
        elapsed = now - self._last_update_time if dt is None else float(dt)
        if not np.isfinite(elapsed) or elapsed < 0:
            raise ValueError("dt must be finite and >= 0")
        self._last_update_time = now

        # Prepare is the first flow-chart branch: search near the previous box.
        search_crop, _ = self._geometry.crop(
            frame, self._center, self._size, self._channel_average, search=True
        )
        return appearance, search_crop, now

    def _inference(
        self,
        search_crop: np.ndarray,
        appearance: _appearance.AppearanceTemplates,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Run backbone/head inference, or return ``None`` for invalid output."""
        # Match search features against the current template features.
        search_features = self._models.features(search_crop)
        classification, localization = self._models.predict(
            appearance.features, search_features
        )
        # Invalid scores cannot safely produce a new box, so follow fallback.
        if (
            not np.isfinite(classification).all()
            or not np.isfinite(localization).all()
            or np.any(localization <= 0)
        ):
            return None
        return classification, localization

    def _bbox_selection(
        self,
        classification: np.ndarray,
        localization: np.ndarray,
        frame_shape: tuple[int, ...],
    ) -> tuple[scoring.BBox, float]:
        """Rank valid candidates and save the selected box for the next frame."""
        # Select applies penalties/windowing, then advances the search state.
        bbox, classifier_confidence = self._geometry.select_box(
            classification, localization, frame_shape, self._center, self._size
        )
        self._center = np.array([bbox.x + bbox.width / 2, bbox.y + bbox.height / 2])
        self._size = np.array([bbox.width, bbox.height])
        return bbox, classifier_confidence

    def _check_appearance(
        self,
        frame: np.ndarray,
        appearance: _appearance.AppearanceTemplates,
        classifier_confidence: float,
        now: float,
    ) -> scoring.AppearanceScores:
        """Compare the selected target with the reference and current template.

        Crop the frame at the center and size chosen by box selection. Compare
        the crop's feature embedding with the fixed reference embedding and the
        current template embedding using cosine similarity. Appearance confidence
        is the lower of the two similarities after mapping each to [0, 1].

        In adaptive mode, update the template when classifier confidence meets
        confidence_threshold and appearance confidence meets
        template_update_threshold. Record now as the time of that update.

        Returns:
            An AppearanceScores tuple containing reference similarity, template similarity, appearance
            confidence, and a flag indicating whether the template was updated.
            With appearance scoring disabled, return (None, None, None, False)
            without extracting features or updating the template.
        """
        if not self.appearance_scoring:
            return scoring.AppearanceScores(None, None, None, False)

        # Compare the selected crop with the fixed reference and current template.
        candidate_crop, _ = self._geometry.crop(
            frame, self._center, self._size, self._channel_average
        )
        candidate_features = self._models.features(candidate_crop)
        can_adapt = (
            self.template_update_mode is TemplateUpdateMode.ADAPTIVE
            and classifier_confidence >= self.confidence_threshold
        )
        # The appearance threshold is the second gate for template adaptation.
        scores = appearance.evaluate(
            candidate_crop,
            candidate_features,
            adaptation_threshold=(
                self.template_update_threshold if can_adapt else None
            ),
            update_rate=self.template_update_rate,
        )
        if scores.template_updated:
            self._last_template_time = now
        return scores

    def _build_result(
        self,
        classifier_confidence: float,
        appearance_scores: scoring.AppearanceScores,
    ) -> scoring.TrackingResult:
        """Apply acceptance thresholds and assemble the public result."""
        appearance_confidence = appearance_scores.appearance_confidence
        # A candidate succeeds only when every enabled confidence gate passes.
        combined = classifier_confidence
        accepted = classifier_confidence >= self.confidence_threshold
        if appearance_confidence is not None:
            combined = (
                (1 - self.appearance_weight) * classifier_confidence
                + self.appearance_weight * appearance_confidence
            )
            accepted = (
                accepted and appearance_confidence >= self.appearance_threshold
            )
        score = scoring.TrackingScore(
            classifier_confidence=classifier_confidence,
            reference_similarity=appearance_scores.reference_similarity,
            template_similarity=appearance_scores.template_similarity,
            combined_score=combined,
            accepted=accepted,
            template_updated=appearance_scores.template_updated,
        )
        self._last_score = score
        return scoring.TrackingResult(success=accepted, bbox=self.bbox, score=score)

    def _failed_result(self) -> scoring.TrackingResult:
        """Return the previous box when model output fails validation."""
        score = scoring.TrackingScore(
            classifier_confidence=0.0,
            reference_similarity=None,
            template_similarity=None,
            combined_score=0.0,
            accepted=False,
            template_updated=False,
        )
        self._last_score = score
        return scoring.TrackingResult(success=False, bbox=self.bbox, score=score)

    @staticmethod
    def _validate_options(
        threads: int,
        confidence_threshold: float,
        appearance_weight: float,
        appearance_threshold: float,
        template_update_threshold: float,
        template_update_rate: float,
    ) -> None:
        if threads < 0:
            raise ValueError("threads must be >= 0")
        values = (
            confidence_threshold,
            appearance_weight,
            appearance_threshold,
            template_update_threshold,
            template_update_rate,
        )
        if any(
            not np.isfinite(value) or not 0 <= value <= 1 for value in values
        ):
            raise ValueError(
                "confidence, weight, threshold, and rate values must be in [0, 1]"
            )

    def _reset_state(self) -> None:
        self._center = None
        self._size = None
        self._channel_average = None
        self._appearance = None
        self._last_score = None
        self._last_template_time = None
        self._last_update_time = None

    def _set_bbox(self, bbox: Sequence[float]) -> None:
        """Set the next search geometry without changing appearance state."""
        values = np.asarray(bbox, dtype=np.float64)
        if values.shape != (4,) or not np.isfinite(values).all():
            raise ValueError("bbox must contain four finite values")
        x, y, width, height = values
        if width <= 0 or height <= 0:
            raise ValueError("bbox width and height must be positive")
        self._center = np.array([x + width / 2, y + height / 2])
        self._size = np.array([width, height])

    def _require_initialized(self) -> _appearance.AppearanceTemplates:
        if self._appearance is None:
            raise RuntimeError("Call init() before using the tracker")
        return self._appearance

    # endregion
