"""Tests for appearance scoring values."""

import numpy as np
import pytest

from nanotracker import cosine_similarity, normalize_embedding


def test_normalize_embedding() -> None:
    """Normalize an embedding to unit length."""
    np.testing.assert_allclose(normalize_embedding(np.array([3.0, 4.0])), [0.6, 0.8])


def test_cosine_similarity() -> None:
    """Calculate cosine similarity for aligned and orthogonal vectors."""
    assert cosine_similarity(
        np.array([1.0, 0.0]), np.array([1.0, 0.0])
    ) == pytest.approx(1.0)
    assert cosine_similarity(
        np.array([1.0, 0.0]), np.array([0.0, 1.0])
    ) == pytest.approx(0.0)


def test_zero_embedding_is_rejected() -> None:
    """Reject an embedding that cannot be normalized."""
    with pytest.raises(ValueError, match="non-zero norm"):
        normalize_embedding(np.zeros(2))
