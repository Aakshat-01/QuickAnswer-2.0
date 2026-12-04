"""NumPy cosine similarity + lightweight IDF keyword hybrid retrieval across attached files."""

from __future__ import annotations

import io
import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from shared.errors import ValidationError
from shared.llm import LLMClient
from shared.logging import get_logger
from shared.storage import LocalStorage

logger = get_logger("quickanswer.chat.retrieval")

DEFAULT_TOP_K = 5
SIMILARITY_FLOOR = 0.30
LOCAL_EMBEDDING_DIM = 384

_STOPWORDS = {
    "what", "which", "who", "whom", "where", "when", "why", "how",
    "is", "are", "was", "were", "be", "been", "being", "do", "does", "did",
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "into", "that", "this", "these", "those",
    "used", "use", "using", "can", "could", "must", "per", "both", "their", "it", "its",
}

_MEM_CACHE: dict[tuple[str, str, str], tuple[np.ndarray, list[dict[str, Any]], str]] = {}


@dataclass(frozen=True)
class RetrievedChunk:
    chunkId: str
    page: int
    text: str
    score: float
    section: str = ""
    embeddingIndex: int = 0
    documentId: str = ""
    filename: str = ""


def clear_retrieval_cache() -> None:
    """Clear in-memory embedding cache (useful in tests)."""
    _MEM_CACHE.clear()


def _tokenize(text: str) -> set[str]:
    return {
        w[:6] if len(w) > 6 else w
        for w in re.findall(r"[a-z0-9]+", text.lower())
        if w not in _STOPWORDS and len(w) > 1
    }


def cosine_top_k(
    query_vector: np.ndarray,
    matrix: np.ndarray,
    chunks: list[dict[str, Any]],
    k: int = DEFAULT_TOP_K,
    min_score: float = SIMILARITY_FLOOR,
    document_id: str = "",
    filename: str = "",
    query_text: Optional[str] = None,
) -> list[RetrievedChunk]:
    """Rank chunks by cosine similarity (blended with IDF keyword signal when query_text is set)."""
    if matrix.size == 0 or len(chunks) == 0:
        return []

    q = np.asarray(query_vector, dtype=np.float32)
    q_norm = np.linalg.norm(q)
    if q_norm == 0:
        return []
    q_unit = q / q_norm

    mat = np.asarray(matrix, dtype=np.float32)
    if mat.ndim != 2 or mat.shape[1] != q_unit.shape[0]:
        return []

    row_norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe_norms = np.where(row_norms == 0, 1.0, row_norms)
    mat_unit = mat / safe_norms

    cos_scores = mat_unit @ q_unit

    if query_text:
        q_terms = _tokenize(query_text)
    else:
        q_terms = set()

    if q_terms:
        n_chunks = len(chunks)
        c_toks = [_tokenize(c.get("text", "")) for c in chunks]
        idfs = {
            t: math.log((n_chunks + 1.0) / (sum(1 for ct in c_toks if t in ct) + 0.5)) + 0.5
            for t in q_terms
        }
        denom = sum(idfs.values()) or 1.0
        final_scores = np.empty(n_chunks, dtype=np.float32)
        for i in range(n_chunks):
            cs = float(cos_scores[i])
            if cs >= 0.18:
                kw = sum(idfs[t] for t in q_terms if t in c_toks[i]) / denom
                final_scores[i] = 0.78 * cs + 0.22 * kw
            else:
                final_scores[i] = cs
    else:
        final_scores = cos_scores

    ranked_indices = np.argsort(final_scores)[::-1]

    results: list[RetrievedChunk] = []
    for idx in ranked_indices:
        score = float(final_scores[int(idx)])
        if score < min_score:
            break
        chunk = chunks[int(idx)]
        results.append(
            RetrievedChunk(
                chunkId=chunk["chunkId"],
                page=int(chunk["page"]),
                section=chunk.get("section", f"Page {chunk['page']}"),
                text=chunk["text"],
                score=round(score, 4),
                embeddingIndex=int(chunk.get("embeddingIndex", idx)),
                documentId=chunk.get("documentId") or document_id,
                filename=chunk.get("filename") or filename,
            )
        )
        if len(results) >= k:
            break
    return results


def current_embedding_model() -> str:
    """Return the active local embedding model name."""
    return os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")


def _reembed_document_vectors(
    user_id: str,
    document_id: str,
    version: str,
    chunks_data: dict[str, Any],
    chunks: list[dict[str, Any]],
    stored_dim: int,
    expected_dim: Optional[int],
    storage: LocalStorage,
    llm_client: Optional[LLMClient] = None,
    db: Optional[Any] = None,
) -> tuple[np.ndarray, list[dict[str, Any]], str]:
    """Re-embed stored chunk texts with the current local model and persist updated vectors."""
    cache_key = (user_id, document_id, version)
    _MEM_CACHE.pop(cache_key, None)

    client = llm_client or LLMClient()
    texts = [str(c.get("text", "")) for c in chunks]
    try:
        new_matrix, new_model = client.embed_texts(texts, batch_size=64)
        new_matrix = np.asarray(new_matrix, dtype=np.float32)
        if new_matrix.ndim != 2 or new_matrix.shape[0] != len(chunks) or (
            expected_dim is not None and new_matrix.shape[1] != expected_dim
        ):
            raise ValueError(f"Unexpected re-embedded matrix shape {new_matrix.shape}")
    except Exception as exc:
        logger.error("Failed to re-embed document %s: %s", document_id, exc)
        msg = "This file was indexed with an older model and needs re-uploading"
        if db is not None:
            try:
                db.mark_document_failed(user_id, document_id, msg)
            except Exception:
                pass
        raise ValidationError(msg) from exc

    new_dim = int(new_matrix.shape[1]) if new_matrix.ndim == 2 and new_matrix.shape[0] > 0 else 0
    npy_buf = io.BytesIO()
    np.save(npy_buf, new_matrix, allow_pickle=False)

    updated_payload = dict(chunks_data)
    updated_payload["embeddingModel"] = new_model
    updated_payload["dimension"] = new_dim
    updated_payload["chunks"] = chunks

    storage.put_vector_object(
        key=f"{user_id}/{document_id}/embeddings.npy",
        body=npy_buf.getvalue(),
    )
    storage.put_vector_object(
        key=f"{user_id}/{document_id}/chunks.json",
        body=json.dumps(updated_payload).encode("utf-8"),
    )

    logger.warning(
        "Re-embedded document %s: stored dim %s != current %s",
        document_id,
        stored_dim,
        new_dim,
    )
    filename = str(updated_payload.get("filename", ""))
    _MEM_CACHE[cache_key] = (new_matrix, chunks, filename)
    return new_matrix, chunks, filename


def load_document_vectors(
    user_id: str,
    document_id: str,
    version: str = "latest",
    storage: Optional[LocalStorage] = None,
    expected_dim: Optional[int] = None,
    expected_model: Optional[str] = None,
    llm_client: Optional[LLMClient] = None,
    db: Optional[Any] = None,
) -> tuple[np.ndarray, list[dict[str, Any]], str]:
    """Load embeddings.npy + chunks.json + filename, self-healing stale vector dimensions."""
    storage = storage or LocalStorage()
    cache_key = (user_id, document_id, version)

    chunks_data: Optional[dict[str, Any]] = None
    if cache_key in _MEM_CACHE:
        matrix, chunks, filename = _MEM_CACHE[cache_key]
    else:
        npy_bytes = storage.get_vector_object(f"{user_id}/{document_id}/embeddings.npy")
        chunks_bytes = storage.get_vector_object(f"{user_id}/{document_id}/chunks.json")
        matrix = np.load(io.BytesIO(npy_bytes), allow_pickle=False)
        chunks_data = json.loads(chunks_bytes.decode("utf-8"))
        chunks = chunks_data.get("chunks", [])
        filename = chunks_data.get("filename", "")
        _MEM_CACHE[cache_key] = (matrix, chunks, filename)

    if expected_dim is not None and len(chunks) > 0:
        stored_dim = int(matrix.shape[1]) if matrix.ndim == 2 and matrix.shape[0] > 0 else 0
        if chunks_data is None:
            chunks_bytes = storage.get_vector_object(f"{user_id}/{document_id}/chunks.json")
            chunks_data = json.loads(chunks_bytes.decode("utf-8"))
        stored_model = str(chunks_data.get("embeddingModel") or "")
        target_model = expected_model or current_embedding_model()

        dim_mismatch = stored_dim != expected_dim
        model_mismatch = (
            bool(stored_model)
            and stored_model != target_model
            and expected_dim == LOCAL_EMBEDDING_DIM
        )
        if dim_mismatch or model_mismatch:
            return _reembed_document_vectors(
                user_id=user_id,
                document_id=document_id,
                version=version,
                chunks_data=chunks_data,
                chunks=chunks,
                stored_dim=stored_dim,
                expected_dim=expected_dim,
                storage=storage,
                llm_client=llm_client,
                db=db,
            )

    return matrix, chunks, filename


def ensure_document_vectors_current(
    user_id: str,
    document_id: str,
    version: str = "latest",
    storage: Optional[LocalStorage] = None,
    llm_client: Optional[LLMClient] = None,
    db: Optional[Any] = None,
) -> bool:
    """Verify stored vectors match the active local 384-dim model; re-embed if stale."""
    storage = storage or LocalStorage()
    load_document_vectors(
        user_id=user_id,
        document_id=document_id,
        version=version,
        storage=storage,
        expected_dim=LOCAL_EMBEDDING_DIM,
        expected_model=current_embedding_model(),
        llm_client=llm_client,
        db=db,
    )
    return True


def count_total_chunks(
    document_ids: list[str],
    versions: Optional[dict[str, str]] = None,
    user_id: str = "",
    storage: Optional[LocalStorage] = None,
) -> int:
    """Return total stored chunk count across attached documents."""
    target_ids = [d for d in document_ids if d and d != "WEB"]
    storage = storage or LocalStorage()
    total = 0
    for doc_id in target_ids:
        ver = (versions or {}).get(doc_id, "latest")
        _, chunks, _ = load_document_vectors(
            user_id=user_id,
            document_id=doc_id,
            version=ver,
            storage=storage,
        )
        total += len(chunks)
    return total


def get_leading_chunks(
    document_ids: list[str],
    per_doc: int = 1,
    question: str = "",
    versions: Optional[dict[str, str]] = None,
    filenames: Optional[dict[str, str]] = None,
    user_id: str = "",
    storage: Optional[LocalStorage] = None,
    llm_client: Optional[LLMClient] = None,
) -> list[RetrievedChunk]:
    """Return the first ``per_doc`` opening chunks (lowest chunk index) of each attached document."""
    target_ids = [d for d in document_ids if d and d != "WEB"]
    if not target_ids:
        return []

    storage = storage or LocalStorage()
    query_vec: Optional[np.ndarray] = None
    expected_dim: Optional[int] = None
    if question and llm_client is not None:
        query_vec = llm_client.embed_query(question)
        expected_dim = int(query_vec.shape[0])

    leading: list[RetrievedChunk] = []
    for doc_id in target_ids:
        ver = (versions or {}).get(doc_id, "latest")
        matrix, chunks, stored_name = load_document_vectors(
            user_id=user_id,
            document_id=doc_id,
            version=ver,
            storage=storage,
            expected_dim=expected_dim,
            llm_client=llm_client,
        )
        if not chunks:
            continue
        fname = (filenames or {}).get(doc_id) or stored_name
        indexed = list(enumerate(chunks))
        indexed.sort(key=lambda pair: (int(pair[1].get("embeddingIndex", pair[0])), int(pair[1].get("page", 1))))

        cos_scores: Optional[np.ndarray] = None
        if query_vec is not None:
            q = np.asarray(query_vec, dtype=np.float32)
            qn = float(np.linalg.norm(q))
            mat = np.asarray(matrix, dtype=np.float32)
            if mat.ndim == 2 and qn > 0 and mat.shape[1] == q.shape[0]:
                rn = np.linalg.norm(mat, axis=1, keepdims=True)
                cos_scores = (mat / np.where(rn == 0, 1.0, rn)) @ (q / qn)

        for idx, chunk in indexed[:per_doc]:
            emb_idx = int(chunk.get("embeddingIndex", idx))
            score = float(cos_scores[emb_idx]) if cos_scores is not None and 0 <= emb_idx < len(cos_scores) else 0.0
            leading.append(
                RetrievedChunk(
                    chunkId=chunk["chunkId"],
                    page=int(chunk["page"]),
                    section=chunk.get("section", f"Page {chunk['page']}"),
                    text=chunk["text"],
                    score=round(score, 4),
                    embeddingIndex=emb_idx,
                    documentId=chunk.get("documentId") or doc_id,
                    filename=chunk.get("filename") or fname,
                )
            )
    return leading


def search(
    question: str,
    documentId: str,
    k: int = DEFAULT_TOP_K,
    userId: str = "",
    version: str = "latest",
    min_score: float = SIMILARITY_FLOOR,
    storage: Optional[LocalStorage] = None,
    llm_client: Optional[LLMClient] = None,
) -> list[RetrievedChunk]:
    """Single-document retrieval interface (kept for compatibility and callers)."""
    if not documentId or documentId == "WEB":
        return []
    return search_documents(
        question=question,
        document_ids=[documentId],
        versions={documentId: version or "latest"},
        k=k,
        user_id=userId,
        min_score=min_score,
        storage=storage,
        llm_client=llm_client,
    )


def search_documents(
    question: str,
    document_ids: list[str],
    versions: Optional[dict[str, str]] = None,
    filenames: Optional[dict[str, str]] = None,
    k: Optional[int] = None,
    user_id: str = "",
    min_score: float = SIMILARITY_FLOOR,
    storage: Optional[LocalStorage] = None,
    llm_client: Optional[LLMClient] = None,
) -> list[RetrievedChunk]:
    """Retrieve and rank chunks across attached documents with per-document guarantees.

    Single-document queries stay at ``k=5``. When multiple documents are attached,
    we first allocate up to 3 floor-clearing chunks per document, then fill remaining
    slots by global score up to ``k = min(12, 5 * len(target_ids))``.
    """
    target_ids = [d for d in document_ids if d and d != "WEB"]
    if not target_ids:
        return []

    n_docs = len(target_ids)
    effective_k = k if k is not None else (DEFAULT_TOP_K if n_docs == 1 else min(12, 5 * n_docs))

    llm_client = llm_client or LLMClient()
    storage = storage or LocalStorage()
    query_vec = llm_client.embed_query(question)
    expected_dim = int(query_vec.shape[0])

    per_doc_hits: list[list[RetrievedChunk]] = []
    for doc_id in target_ids:
        ver = (versions or {}).get(doc_id, "latest")
        matrix, chunks, stored_name = load_document_vectors(
            user_id=user_id,
            document_id=doc_id,
            version=ver,
            storage=storage,
            expected_dim=expected_dim,
            llm_client=llm_client,
        )
        fname = (filenames or {}).get(doc_id) or stored_name
        hits = cosine_top_k(
            query_vec,
            matrix,
            chunks,
            k=effective_k,
            min_score=min_score,
            document_id=doc_id,
            filename=fname,
            query_text=question,
        )
        per_doc_hits.append(hits)

    if n_docs == 1:
        return per_doc_hits[0][:effective_k]

    selected: list[RetrievedChunk] = []
    seen_keys: set[tuple[str, str]] = set()
    overflow: list[RetrievedChunk] = []

    # Round-robin up to 3 chunks per document so every attached file gets representation
    for slot_idx in range(3):
        for hits in per_doc_hits:
            if len(selected) >= effective_k:
                break
            if slot_idx < len(hits):
                h = hits[slot_idx]
                key = (h.documentId, h.chunkId)
                if key not in seen_keys:
                    seen_keys.add(key)
                    selected.append(h)

    for hits in per_doc_hits:
        for h in hits[3:]:
            key = (h.documentId, h.chunkId)
            if key not in seen_keys:
                overflow.append(h)

    overflow.sort(key=lambda h: h.score, reverse=True)
    for h in overflow:
        if len(selected) >= effective_k:
            break
        key = (h.documentId, h.chunkId)
        if key not in seen_keys:
            seen_keys.add(key)
            selected.append(h)

    selected.sort(key=lambda h: h.score, reverse=True)
    return selected[:effective_k]


def fallback_broad_chunks(
    question: str,
    document_ids: list[str],
    versions: Optional[dict[str, str]] = None,
    filenames: Optional[dict[str, str]] = None,
    user_id: str = "",
    relaxed_floor: float = 0.15,
    storage: Optional[LocalStorage] = None,
    llm_client: Optional[LLMClient] = None,
) -> list[RetrievedChunk]:
    """Fallback for broad whole-document questions when standard retrieval returns zero hits.

    Returns the first 2 opening chunks (lowest embedding/chunk index) of each attached
    document plus each document's highest-scoring chunk clearing ``relaxed_floor``.
    """
    target_ids = [d for d in document_ids if d and d != "WEB"]
    if not target_ids:
        return []

    llm_client = llm_client or LLMClient()
    storage = storage or LocalStorage()
    query_vec = llm_client.embed_query(question)
    expected_dim = int(query_vec.shape[0])

    q = np.asarray(query_vec, dtype=np.float32)
    q_norm = float(np.linalg.norm(q))
    q_unit = (q / q_norm) if q_norm > 0 else q

    results: list[RetrievedChunk] = []
    seen_keys: set[tuple[str, str]] = set()

    for doc_id in target_ids:
        ver = (versions or {}).get(doc_id, "latest")
        matrix, chunks, stored_name = load_document_vectors(
            user_id=user_id,
            document_id=doc_id,
            version=ver,
            storage=storage,
            expected_dim=expected_dim,
            llm_client=llm_client,
        )
        if not chunks:
            continue
        fname = (filenames or {}).get(doc_id) or stored_name

        # Compute raw cosine scores cleanly when matrix dimensions match
        cos_scores: Optional[np.ndarray] = None
        mat = np.asarray(matrix, dtype=np.float32)
        if mat.ndim == 2 and q_norm > 0 and mat.shape[1] == q_unit.shape[0]:
            row_norms = np.linalg.norm(mat, axis=1, keepdims=True)
            safe_norms = np.where(row_norms == 0, 1.0, row_norms)
            cos_scores = (mat / safe_norms) @ q_unit

        indexed = list(enumerate(chunks))
        indexed.sort(key=lambda pair: (int(pair[1].get("embeddingIndex", pair[0])), int(pair[1].get("page", 1))))

        for idx, chunk in indexed[:2]:
            key = (doc_id, chunk["chunkId"])
            if key in seen_keys:
                continue
            seen_keys.add(key)
            emb_idx = int(chunk.get("embeddingIndex", idx))
            score = float(cos_scores[emb_idx]) if cos_scores is not None and 0 <= emb_idx < len(cos_scores) else 0.0
            results.append(
                RetrievedChunk(
                    chunkId=chunk["chunkId"],
                    page=int(chunk["page"]),
                    section=chunk.get("section", f"Page {chunk['page']}"),
                    text=chunk["text"],
                    score=round(score, 4),
                    embeddingIndex=emb_idx,
                    documentId=chunk.get("documentId") or doc_id,
                    filename=chunk.get("filename") or fname,
                )
            )

        best_relaxed = cosine_top_k(
            query_vec,
            matrix,
            chunks,
            k=1,
            min_score=relaxed_floor,
            document_id=doc_id,
            filename=fname,
            query_text=question,
        )
        for hit in best_relaxed:
            key = (doc_id, hit.chunkId)
            if key not in seen_keys:
                seen_keys.add(key)
                results.append(hit)

    return results
