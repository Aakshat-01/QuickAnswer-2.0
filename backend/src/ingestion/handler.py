"""Background file ingestion worker (extract -> chunk -> embed -> local vector index)."""

from __future__ import annotations

import io
import json
import uuid
from typing import Any

import numpy as np

from ingestion.chunking import chunk_pages
from ingestion.embed import embed_chunks
from ingestion.extract import NoExtractableTextError, extract_pages_from_bytes
from shared.db import QuickAnswerDB
from shared.llm import LLMClient
from shared.logging import get_logger, log_event
from shared.storage import LocalStorage

logger = get_logger("quickanswer.ingestion")


def process_ingestion_job(
    user_id: str,
    document_id: str,
    filename: str,
    storage_key: str,
    db: QuickAnswerDB | None = None,
    storage: LocalStorage | None = None,
    llm_client: LLMClient | None = None,
) -> dict[str, Any]:
    """Extract, chunk, embed, and store vectors idempotently for any supported file."""
    db = db or QuickAnswerDB()
    storage = storage or LocalStorage()
    llm_client = llm_client or LLMClient()

    log_event(logger, "ingestion_started", userId=user_id, documentId=document_id, filename=filename)
    db.mark_document_processing(user_id, document_id)

    try:
        raw_bytes = storage.read_upload_bytes(storage_key)
        pages = extract_pages_from_bytes(raw_bytes, filename=filename)
        chunks = chunk_pages(pages)
        matrix, model_name = embed_chunks(chunks, llm_client=llm_client)
    except NoExtractableTextError as exc:
        db.mark_document_failed(user_id, document_id, str(exc))
        log_event(
            logger,
            "ingestion_failed_no_text",
            userId=user_id,
            documentId=document_id,
            reason=str(exc),
        )
        return {"status": "FAILED", "documentId": document_id, "reason": str(exc)}
    except Exception as exc:
        db.mark_document_failed(user_id, document_id, f"Ingestion error: {exc}")
        logger.exception("Ingestion failed for %s: %s", document_id, exc)
        return {"status": "FAILED", "documentId": document_id, "reason": str(exc)}

    dimension = int(matrix.shape[1]) if matrix.ndim == 2 and matrix.shape[0] > 0 else 0
    version = str(uuid.uuid4())[:8]

    npy_buf = io.BytesIO()
    np.save(npy_buf, matrix.astype(np.float32), allow_pickle=False)

    section_map = {p.page: p.section for p in pages}
    chunks_payload = {
        "documentId": document_id,
        "filename": filename,
        "version": version,
        "embeddingModel": model_name,
        "dimension": dimension,
        "chunks": [
            {
                "chunkId": c.chunkId,
                "page": c.page,
                "section": section_map.get(c.page, f"Page {c.page}"),
                "text": c.text,
                "embeddingIndex": idx,
            }
            for idx, c in enumerate(chunks)
        ],
    }

    storage.put_vector_object(
        key=f"{user_id}/{document_id}/embeddings.npy",
        body=npy_buf.getvalue(),
    )
    storage.put_vector_object(
        key=f"{user_id}/{document_id}/chunks.json",
        body=json.dumps(chunks_payload).encode("utf-8"),
    )

    page_count = max(p.page for p in pages)
    db.mark_document_ready(
        user_id=user_id,
        document_id=document_id,
        pages=page_count,
        chunk_count=len(chunks),
        version=version,
    )
    log_event(
        logger,
        "ingestion_completed",
        userId=user_id,
        documentId=document_id,
        pages=page_count,
        chunkCount=len(chunks),
    )
    return {
        "status": "READY",
        "documentId": document_id,
        "pages": page_count,
        "chunkCount": len(chunks),
    }
