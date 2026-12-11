"""Strict shared encoder for the rubric-required all-MiniLM-L6-v2 model.

Final evaluation must never silently substitute hashing or another embedding
backend. If the model cannot be loaded, fail with an actionable error so the
user can fix the environment instead of producing misleading metrics.
"""
from functools import lru_cache

import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384


@lru_cache(maxsize=1)
def _load_model():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "The required embedding dependency is missing. Install the pinned "
            "requirements with: python -m pip install -r requirements.txt"
        ) from exc

    try:
        return SentenceTransformer(MODEL_NAME)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load {MODEL_NAME}. Check internet access on the first "
            "run or verify that the model is cached, then rerun the evaluation. "
            "No fallback embeddings are generated."
        ) from exc


def get_embedding_backend():
    """Return the exact embedding model used by this module."""
    return MODEL_NAME


def encode(texts):
    """Encode text with real MiniLM and return a float32 (n, 384) array."""
    texts = [str(text) for text in texts]
    if not texts:
        return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

    model = _load_model()
    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=False,
        show_progress_bar=False,
    )
    vectors = np.asarray(vectors, dtype=np.float32)

    if vectors.ndim != 2 or vectors.shape != (len(texts), EMBEDDING_DIM):
        raise ValueError(
            f"{MODEL_NAME} must return shape ({len(texts)}, {EMBEDDING_DIM}); "
            f"received {vectors.shape}."
        )
    if not np.isfinite(vectors).all():
        raise ValueError("MiniLM returned non-finite embedding values.")

    return vectors
