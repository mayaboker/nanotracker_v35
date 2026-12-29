"""Appearance scoring values and cosine-similarity helpers."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np


class BBox(NamedTuple):
    """Pixel bounding box with a top-left origin and xywh tuple order."""

    x: float
    y: float
    width: float
    height: float


class AppearanceScores(NamedTuple):
    """Appearance measurements and adaptation status for one candidate."""

    reference_similarity: float | None
    template_similarity: float | None
    appearance_confidence: float | None
    template_updated: bool


@dataclass(frozen=True, slots=True)
class TrackingScore:
    """Scores produced for one tracking update."""

    classifier_confidence: float
    reference_similarity: float | None
    template_similarity: float | None
    combined_score: float
    accepted: bool
    template_updated: bool


@dataclass(frozen=True, slots=True)
class TrackingResult:
    """Result returned by a tracker update."""

    success: bool
    bbox: BBox
    score: TrackingScore


def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    """Return an L2-normalized copy of an embedding."""
    vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("embedding must have a finite, non-zero norm")
    return vector / norm


def cosine_similarity(first: np.ndarray, second: np.ndarray) -> float:
    """Return cosine similarity for two finite, non-zero embeddings."""
    left = normalize_embedding(first)
    right = normalize_embedding(second)
    similarity = float(np.dot(left, right))
    return float(np.clip(similarity, -1.0, 1.0))
