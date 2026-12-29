"""Per-target appearance templates and their update policy."""

from collections.abc import Callable

import numpy as np

from nanotracker import scoring


class AppearanceTemplates:
    """Keep a fixed reference and a mutable template for one target."""

    def __init__(self, tensor: np.ndarray, features: np.ndarray) -> None:
        self.features = features
        self._tensor = tensor
        self._reference_embedding = _embedding(features)
        self._template_embedding = self._reference_embedding.copy()

    def evaluate(
        self,
        candidate: np.ndarray,
        features: np.ndarray,
        *,
        adaptation_threshold: float | None,
        update_rate: float,
    ) -> scoring.AppearanceScores:
        """Return both similarities, appearance confidence, and adaptation status."""
        candidate_embedding = _embedding(features)
        reference_similarity = scoring.cosine_similarity(
            self._reference_embedding, candidate_embedding
        )
        template_similarity = scoring.cosine_similarity(
            self._template_embedding, candidate_embedding
        )
        confidence = min(
            (reference_similarity + 1) / 2,
            (template_similarity + 1) / 2,
        )
        updated = (
            adaptation_threshold is not None
            and confidence >= adaptation_threshold
        )
        if updated:
            blended = (
                1 - update_rate
            ) * self._template_embedding + update_rate * candidate_embedding
            self._template_embedding = scoring.normalize_embedding(blended)
            self.features = features
            self._tensor = candidate
        return scoring.AppearanceScores(
            reference_similarity=reference_similarity,
            template_similarity=template_similarity,
            appearance_confidence=confidence,
            template_updated=updated,
        )

    def refresh(
        self,
        tensor: np.ndarray,
        extract_features: Callable[[np.ndarray], np.ndarray],
        *,
        elapsed: float,
        cutoff_hz: float,
    ) -> None:
        """Replace the mutable template, applying the pixel low-pass if enabled."""
        if cutoff_hz > 0:
            alpha = float(-np.expm1(-2 * np.pi * cutoff_hz * elapsed))
            tensor = self._tensor + np.float32(alpha) * (tensor - self._tensor)
        features = extract_features(tensor)
        embedding = _embedding(features)
        self._tensor = tensor
        self.features = features
        self._template_embedding = embedding


def _embedding(features: np.ndarray) -> np.ndarray:
    return scoring.normalize_embedding(np.mean(features, axis=(2, 3)))
