"""Integration tests for SQLite persistence, local file/vector storage, ingestion, and eval."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import numpy as np
import pytest

from eval.handler import run_evaluation
from eval.sample_docs import SAMPLE_DOCUMENTS, build_minimal_pdf
from ingestion.handler import process_ingestion_job
from shared.db import QuickAnswerDB
from shared.errors import NotFoundError, RateLimitError
from shared.llm import LLMResult
from shared.storage import LocalStorage


@pytest.fixture()
def local_env(tmp_path):
    db = QuickAnswerDB(db_path=tmp_path / "test.db")
    storage = LocalStorage(base_dir=tmp_path / "store")
    yield db, storage
    db.close()


def test_ingestion_idempotency_and_local_vectors(local_env):
    db, storage = local_env
    user = db.create_user("alice@example.com", "hash", "salt", name="Alice")
    pdf_bytes = build_minimal_pdf(SAMPLE_DOCUMENTS["attention_paper.pdf"].pages)
    storage_key = storage.save_upload(user.userId, "doc-1", "attention_paper.pdf", pdf_bytes)
    db.create_queued_document(user.userId, "doc-1", "attention_paper.pdf", "pdf", storage_key, len(pdf_bytes))

    mock_llm = MagicMock()
    mock_llm.embed_texts.side_effect = lambda texts, batch_size=100: (
        np.ones((len(texts), 4), dtype=np.float32),
        "gemini-embedding-001",
    )

    res1 = process_ingestion_job(
        user.userId, "doc-1", "attention_paper.pdf", storage_key, db=db, storage=storage, llm_client=mock_llm
    )
    res2 = process_ingestion_job(
        user.userId, "doc-1", "attention_paper.pdf", storage_key, db=db, storage=storage, llm_client=mock_llm
    )

    assert res1["status"] == "READY"
    assert res2["status"] == "READY"
    assert res1["chunkCount"] == res2["chunkCount"]

    doc = db.get_document(user.userId, "doc-1")
    assert doc.status == "READY"
    assert doc.pages == 4

    chunks_obj = json.loads(storage.get_vector_object(f"{user.userId}/doc-1/chunks.json"))
    assert len(chunks_obj["chunks"]) == res1["chunkCount"]


def test_delete_document_leaves_no_orphaned_items(local_env):
    db, storage = local_env
    user = db.create_user("alice@example.com", "hash", "salt")
    storage_key = storage.save_upload(user.userId, "doc-del", "notes.txt", b"Hello world notes")
    storage.put_vector_object(f"{user.userId}/doc-del/embeddings.npy", b"npy")
    storage.put_vector_object(f"{user.userId}/doc-del/chunks.json", b"{}")

    db.create_queued_document(user.userId, "doc-del", "notes.txt", "txt", storage_key, 17)
    chat = db.create_chat(user.userId, "chat-1", "doc-del")
    db.append_message(user.userId, chat.chatId, "m1", "user", "What is in notes?")
    db.append_message(user.userId, chat.chatId, "m2", "assistant", "Hello world [1].")

    deleted = db.delete_document_cascade(user.userId, "doc-del")
    storage.delete_document_and_vectors(user.userId, "doc-del", deleted["storageKey"])

    with pytest.raises(NotFoundError):
        db.get_document(user.userId, "doc-del")
    with pytest.raises(NotFoundError):
        db.get_chat(user.userId, chat.chatId)
    with pytest.raises(NotFoundError):
        storage.read_upload_bytes(storage_key)
    with pytest.raises(NotFoundError):
        storage.get_vector_object(f"{user.userId}/doc-del/chunks.json")


def test_cross_user_access_blocked_and_usage_cap(local_env):
    db, storage = local_env
    u1 = db.create_user("u1@example.com", "h", "s", daily_cap=2)
    u2 = db.create_user("u2@example.com", "h", "s", daily_cap=2)

    key = storage.save_upload(u1.userId, "doc-secret", "secret.txt", b"Top secret")
    db.create_queued_document(u1.userId, "doc-secret", "secret.txt", "txt", key, 10)

    with pytest.raises(NotFoundError):
        db.get_document(u2.userId, "doc-secret")
    with pytest.raises(NotFoundError):
        db.delete_document_cascade(u2.userId, "doc-secret")

    assert db.increment_usage_or_raise(u1.userId, daily_cap=2) == 1
    assert db.increment_usage_or_raise(u1.userId, daily_cap=2) == 2
    with pytest.raises(RateLimitError):
        db.increment_usage_or_raise(u1.userId, daily_cap=2)


def test_eval_harness_persists_report_locally(local_env):
    db, storage = local_env

    mock_llm = MagicMock()
    mock_llm.embed_texts.side_effect = lambda texts, batch_size=100: (
        np.ones((len(texts), 8), dtype=np.float32),
        "gemini-embedding-001",
    )
    mock_llm.embed_query.return_value = np.ones((8,), dtype=np.float32)

    def fake_chat(**kwargs):
        if kwargs.get("provider_override") == "gemini":
            return LLMResult(text='{"grounded": 1}', provider="gemini", model="gemini-2.5-flash")
        user_content = kwargs["messages"][-1]["content"]
        if any(
            kw in user_content
            for kw in ("financial training budget", "dental", "vesting", "tokenizer", "Paxos")
        ):
            return LLMResult(
                text="The provided document does not contain this information.",
                provider="groq",
                model="llama-3.3-70b-versatile",
                prompt_tokens=100,
                completion_tokens=20,
            )
        return LLMResult(
            text="Grounded answer from document [1].",
            provider="groq",
            model="llama-3.3-70b-versatile",
            prompt_tokens=150,
            completion_tokens=30,
        )

    mock_llm.chat_completion.side_effect = fake_chat

    result = run_evaluation(
        run_id="run-local-1",
        dataset_version="v1",
        db=db,
        storage=storage,
        llm_client=mock_llm,
        persist=True,
    )
    assert result.status == "COMPLETED"
    assert result.metrics is not None
    assert result.metrics.totalQuestions == 30
    assert result.metrics.refusalAccuracy == 1.0

    stored = db.get_eval_run("latest")
    assert stored.runId == "run-local-1"
    raw = storage.get_vector_object("eval/run-local-1.json")
    assert b"run-local-1" in raw


def test_multi_file_chat_retrieval_and_citations(local_env):
    from chat.retrieval import search_documents, clear_retrieval_cache

    clear_retrieval_cache()
    db, storage = local_env
    user = db.create_user("multi@example.com", "hash", "salt")

    k1 = storage.save_upload(user.userId, "d1", "alpha.txt", b"Alpha project uses FastAPI and SQLite.")
    k2 = storage.save_upload(user.userId, "d2", "beta.txt", b"Beta project uses React and TypeScript.")
    db.create_queued_document(user.userId, "d1", "alpha.txt", "txt", k1, 38)
    db.create_queued_document(user.userId, "d2", "beta.txt", "txt", k2, 39)

    mock_llm = MagicMock()
    mock_llm.embed_texts.side_effect = [
        (np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), "all-MiniLM-L6-v2"),
        (np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32), "all-MiniLM-L6-v2"),
    ]
    process_ingestion_job(user.userId, "d1", "alpha.txt", k1, db=db, storage=storage, llm_client=mock_llm)
    process_ingestion_job(user.userId, "d2", "beta.txt", k2, db=db, storage=storage, llm_client=mock_llm)

    chat = db.create_chat(user.userId, "chat-multi", document_ids=["d1", "d2"])
    assert chat.documentIds == ["d1", "d2"]

    mock_llm.embed_query.return_value = np.array([0.7, 0.7, 0.0, 0.0], dtype=np.float32)
    hits = search_documents(
        question="What technologies do Alpha and Beta use?",
        document_ids=chat.documentIds,
        user_id=user.userId,
        storage=storage,
        llm_client=mock_llm,
    )
    assert len(hits) == 2
    assert {h.filename for h in hits} == {"alpha.txt", "beta.txt"}

