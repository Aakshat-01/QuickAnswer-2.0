"""Local CPU embeddings via sentence-transformers (all-MiniLM-L6-v2, 384-dim)."""

from __future__ import annotations

import os
import threading
from typing import Any, Optional

import numpy as np

from ingestion.chunking import TextChunk

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
_MODEL_LOCK = threading.Lock()
_CACHED_MODEL: Optional[Any] = None
_CACHED_MODEL_NAME: Optional[str] = None


def get_embedding_model(model_name: Optional[str] = None) -> tuple[Any, str]:
    """Lazily load and cache the local SentenceTransformer model on CPU."""
    global _CACHED_MODEL, _CACHED_MODEL_NAME
    target = model_name or os.environ.get("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    with _MODEL_LOCK:
        if _CACHED_MODEL is not None and _CACHED_MODEL_NAME == target:
            return _CACHED_MODEL, target
        from sentence_transformers import SentenceTransformer

        try:
            model = SentenceTransformer(target, device="cpu", local_files_only=True)
        except Exception:
            model = SentenceTransformer(target, device="cpu")
        _CACHED_MODEL = model
        _CACHED_MODEL_NAME = target
        return model, target


def embed_texts_local(texts: list[str], batch_size: int = 64) -> tuple[np.ndarray, str]:
    """Encode texts into normalized 384-dim float32 embeddings locally on CPU."""
    target = os.environ.get("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    if not texts:
        return np.zeros((0, 384), dtype=np.float32), target

    model, model_name = get_embedding_model(target)
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(vecs, dtype=np.float32), model_name


def embed_chunks(
    chunks: list[TextChunk], llm_client: Any = None
) -> tuple[np.ndarray, str]:
    """Compute embeddings via the provider abstraction (delegates to local model by default)."""
    texts = [c.text for c in chunks]
    if llm_client is not None:
        return llm_client.embed_texts(texts, batch_size=64)
    return embed_texts_local(texts, batch_size=64)
