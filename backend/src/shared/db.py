"""Thread-safe local SQLite repository for users, refresh tokens, documents, multi-file chats, messages, usage, and evals."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from shared.errors import NotFoundError, RateLimitError, ValidationError
from shared.models import (
    ChatItem,
    Citation,
    DocumentItem,
    DocumentStatus,
    EvalMetrics,
    EvalPerQuestionResult,
    EvalRunResult,
    MessageItem,
    UserProfile,
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def utc_today_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


class QuickAnswerDB:
    """SQLite persistence layer for QuickAnswer 2.0."""

    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        default_dir = Path(__file__).resolve().parents[2] / "data"
        data_dir = Path(os.environ.get("DATA_DIR", str(default_dir)))
        self.db_path = Path(db_path) if db_path else (data_dir / "quickanswer.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    email TEXT UNIQUE NOT NULL,
                    name TEXT NOT NULL DEFAULT '',
                    password_hash TEXT NOT NULL,
                    salt TEXT NOT NULL DEFAULT '',
                    daily_cap INTEGER NOT NULL DEFAULT 50,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS refresh_tokens (
                    token_hash TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    expires_at INTEGER NOT NULL,
                    revoked INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_refresh_user ON refresh_tokens(user_id);

                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    storage_key TEXT NOT NULL,
                    status TEXT NOT NULL,
                    pages INTEGER NOT NULL DEFAULT 0,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    version TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_docs_user ON documents(user_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS chats (
                    chat_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    document_id TEXT NOT NULL DEFAULT 'WEB',
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    message_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chats_user ON chats(user_id, updated_at DESC);

                CREATE TABLE IF NOT EXISTS chat_documents (
                    chat_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    attached_at TEXT NOT NULL,
                    PRIMARY KEY (chat_id, document_id)
                );
                CREATE INDEX IF NOT EXISTS idx_chat_docs_doc ON chat_documents(document_id);

                CREATE TABLE IF NOT EXISTS messages (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    message_id TEXT NOT NULL,
                    chat_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    text TEXT NOT NULL,
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    agent_used TEXT,
                    latency_ms INTEGER,
                    token_count INTEGER,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_msgs_chat ON messages(chat_id, seq ASC);

                CREATE TABLE IF NOT EXISTS usage_counters (
                    user_id TEXT NOT NULL,
                    date_str TEXT NOT NULL,
                    questions INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (user_id, date_str)
                );

                CREATE TABLE IF NOT EXISTS eval_runs (
                    run_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    dataset_version TEXT NOT NULL,
                    metrics_json TEXT,
                    per_question_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    error TEXT
                );
                """
            )
            # Backfill existing single-doc chats into many-to-many chat_documents
            self._conn.execute(
                """
                INSERT OR IGNORE INTO chat_documents (chat_id, document_id, attached_at)
                SELECT chat_id, document_id, created_at
                FROM chats
                WHERE document_id IS NOT NULL AND document_id != 'WEB' AND document_id != ''
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # Users & Refresh Tokens
    # ------------------------------------------------------------------
    def create_user(
        self,
        email: str,
        password_hash: str,
        salt: str = "",
        name: str = "",
        daily_cap: Optional[int] = None,
    ) -> UserProfile:
        normalized_email = email.strip().lower()
        cap = daily_cap or int(os.environ.get("DAILY_QUESTION_CAP", "50"))
        user_id = str(uuid.uuid4())
        now = utc_now_iso()
        with self._lock:
            existing = self._conn.execute(
                "SELECT 1 FROM users WHERE email = ?", (normalized_email,)
            ).fetchone()
            if existing:
                raise ValidationError("An account with this email already exists.")
            self._conn.execute(
                """
                INSERT INTO users (user_id, email, name, password_hash, salt, daily_cap, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (user_id, normalized_email, name.strip(), password_hash, salt, cap, now),
            )
            self._conn.commit()
        return UserProfile(userId=user_id, email=normalized_email, name=name.strip(), dailyCap=cap)

    def get_user_auth_by_email(self, email: str) -> Optional[dict[str, Any]]:
        normalized_email = email.strip().lower()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM users WHERE email = ?", (normalized_email,)
            ).fetchone()
        return dict(row) if row else None

    def get_user_profile(self, user_id: str) -> UserProfile:
        with self._lock:
            row = self._conn.execute(
                "SELECT user_id, email, name, daily_cap FROM users WHERE user_id = ?", (user_id,)
            ).fetchone()
        if not row:
            raise NotFoundError("User not found")
        return UserProfile(
            userId=row["user_id"],
            email=row["email"],
            name=row["name"],
            dailyCap=int(row["daily_cap"]),
        )

    def store_refresh_token(self, token_hash: str, user_id: str, expires_at: int) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO refresh_tokens (token_hash, user_id, expires_at, revoked, created_at)
                VALUES (?, ?, ?, 0, ?)
                """,
                (token_hash, user_id, expires_at, utc_now_iso()),
            )
            self._conn.commit()

    def get_refresh_token(self, token_hash: str) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM refresh_tokens WHERE token_hash = ?", (token_hash,)
            ).fetchone()
        return dict(row) if row else None

    def revoke_refresh_token(self, token_hash: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE refresh_tokens SET revoked = 1 WHERE token_hash = ?", (token_hash,)
            )
            self._conn.commit()

    def revoke_all_user_refresh_tokens(self, user_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE refresh_tokens SET revoked = 1 WHERE user_id = ?", (user_id,)
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Usage Counters
    # ------------------------------------------------------------------
    def get_usage(self, user_id: str, date_str: Optional[str] = None) -> tuple[int, int]:
        day = date_str or utc_today_str()
        default_cap = int(os.environ.get("DAILY_QUESTION_CAP", "50"))
        with self._lock:
            u_row = self._conn.execute(
                "SELECT daily_cap FROM users WHERE user_id = ?", (user_id,)
            ).fetchone()
            cap = int(u_row["daily_cap"]) if u_row else default_cap
            c_row = self._conn.execute(
                "SELECT questions FROM usage_counters WHERE user_id = ? AND date_str = ?",
                (user_id, day),
            ).fetchone()
            questions = int(c_row["questions"]) if c_row else 0
        return questions, cap

    def increment_usage_or_raise(
        self, user_id: str, daily_cap: Optional[int] = None, date_str: Optional[str] = None
    ) -> int:
        day = date_str or utc_today_str()
        cap = daily_cap or int(os.environ.get("DAILY_QUESTION_CAP", "50"))
        with self._lock:
            row = self._conn.execute(
                "SELECT questions FROM usage_counters WHERE user_id = ? AND date_str = ?",
                (user_id, day),
            ).fetchone()
            current = int(row["questions"]) if row else 0
            if current >= cap:
                raise RateLimitError(
                    f"Daily question cap of {cap} reached. Please try again tomorrow."
                )
            new_val = current + 1
            self._conn.execute(
                """
                INSERT INTO usage_counters (user_id, date_str, questions)
                VALUES (?, ?, ?)
                ON CONFLICT(user_id, date_str) DO UPDATE SET questions = excluded.questions
                """,
                (user_id, day, new_val),
            )
            self._conn.commit()
        return new_val

    # ------------------------------------------------------------------
    # Documents
    # ------------------------------------------------------------------
    def create_queued_document(
        self,
        user_id: str,
        document_id: str,
        filename: str,
        file_type: str,
        storage_key: str,
        size_bytes: int,
    ) -> DocumentItem:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO documents
                (document_id, user_id, filename, file_type, storage_key, status, pages, chunk_count, size_bytes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 0, 0, ?, ?)
                """,
                (
                    document_id,
                    user_id,
                    filename,
                    file_type,
                    storage_key,
                    DocumentStatus.QUEUED.value,
                    size_bytes,
                    now,
                ),
            )
            self._conn.commit()
        return self.get_document(user_id, document_id)

    def get_document(self, user_id: str, document_id: str) -> DocumentItem:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE document_id = ? AND user_id = ?",
                (document_id, user_id),
            ).fetchone()
        if not row:
            raise NotFoundError("Document not found")
        return self._row_to_doc(row)

    def get_document_raw(self, user_id: str, document_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE document_id = ? AND user_id = ?",
                (document_id, user_id),
            ).fetchone()
        if not row:
            raise NotFoundError("Document not found")
        return dict(row)

    def list_documents(self, user_id: str) -> list[DocumentItem]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM documents WHERE user_id = ? ORDER BY created_at DESC",
                (user_id,),
            ).fetchall()
        return [self._row_to_doc(r) for r in rows]

    def mark_document_processing(self, user_id: str, document_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE documents SET status = ? WHERE document_id = ? AND user_id = ?",
                (DocumentStatus.PROCESSING.value, document_id, user_id),
            )
            self._conn.commit()

    def mark_document_ready(
        self, user_id: str, document_id: str, pages: int, chunk_count: int, version: str
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE documents
                SET status = ?, pages = ?, chunk_count = ?, version = ?, error = NULL
                WHERE document_id = ? AND user_id = ?
                """,
                (DocumentStatus.READY.value, pages, chunk_count, version, document_id, user_id),
            )
            self._conn.commit()

    def mark_document_failed(self, user_id: str, document_id: str, error: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE documents SET status = ?, error = ? WHERE document_id = ? AND user_id = ?",
                (DocumentStatus.FAILED.value, error[:1000], document_id, user_id),
            )
            self._conn.commit()

    def delete_document_cascade(self, user_id: str, document_id: str) -> dict[str, Any]:
        with self._lock:
            doc = self._conn.execute(
                "SELECT storage_key FROM documents WHERE document_id = ? AND user_id = ?",
                (document_id, user_id),
            ).fetchone()
            if not doc:
                raise NotFoundError("Document not found")

            # Remove from many-to-many join table; delete chats that only belonged to this document
            linked_rows = self._conn.execute(
                "SELECT chat_id FROM chat_documents WHERE document_id = ?",
                (document_id,),
            ).fetchall()
            linked_chat_ids = [r["chat_id"] for r in linked_rows]
            self._conn.execute("DELETE FROM chat_documents WHERE document_id = ?", (document_id,))

            deleted_chats: list[str] = []
            for cid in linked_chat_ids:
                remaining = self._conn.execute(
                    "SELECT document_id FROM chat_documents WHERE chat_id = ? ORDER BY attached_at ASC",
                    (cid,),
                ).fetchall()
                if not remaining:
                    self._conn.execute("DELETE FROM messages WHERE chat_id = ?", (cid,))
                    self._conn.execute(
                        "DELETE FROM chats WHERE chat_id = ? AND user_id = ?", (cid, user_id)
                    )
                    deleted_chats.append(cid)
                else:
                    self._conn.execute(
                        "UPDATE chats SET document_id = ? WHERE chat_id = ? AND user_id = ?",
                        (remaining[0]["document_id"], cid, user_id),
                    )

            # Also handle any legacy chats referencing document_id directly
            legacy_rows = self._conn.execute(
                "SELECT chat_id FROM chats WHERE user_id = ? AND document_id = ?",
                (user_id, document_id),
            ).fetchall()
            for r in legacy_rows:
                cid = r["chat_id"]
                self._conn.execute("DELETE FROM messages WHERE chat_id = ?", (cid,))
                self._conn.execute("DELETE FROM chats WHERE chat_id = ? AND user_id = ?", (cid, user_id))
                deleted_chats.append(cid)

            self._conn.execute(
                "DELETE FROM documents WHERE document_id = ? AND user_id = ?",
                (document_id, user_id),
            )
            self._conn.commit()
        return {"storageKey": doc["storage_key"], "chatIds": deleted_chats}

    # ------------------------------------------------------------------
    # Chats & Multi-File Attachments & Messages
    # ------------------------------------------------------------------
    def _normalize_doc_ids(
        self,
        user_id: str,
        document_id: Optional[str] = None,
        document_ids: Optional[list[str]] = None,
    ) -> list[str]:
        raw: list[str] = []
        if document_ids is not None:
            raw.extend(document_ids)
        elif document_id and document_id != "WEB":
            raw.append(document_id)

        unique: list[str] = []
        for did in raw:
            if did and did != "WEB" and did not in unique:
                self.get_document(user_id, did)
                unique.append(did)
        return unique

    def create_chat(
        self,
        user_id: str,
        chat_id: str,
        document_id: Optional[str] = None,
        document_ids: Optional[list[str]] = None,
    ) -> ChatItem:
        attached = self._normalize_doc_ids(user_id, document_id=document_id, document_ids=document_ids)
        primary_doc = attached[0] if attached else "WEB"
        now = utc_now_iso()
        title = "New Chat" if not attached else "New File Chat"
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO chats (chat_id, user_id, document_id, title, summary, message_count, created_at, updated_at)
                VALUES (?, ?, ?, ?, '', 0, ?, ?)
                """,
                (chat_id, user_id, primary_doc, title, now, now),
            )
            for did in attached:
                self._conn.execute(
                    "INSERT OR IGNORE INTO chat_documents (chat_id, document_id, attached_at) VALUES (?, ?, ?)",
                    (chat_id, did, now),
                )
            self._conn.commit()
        return self.get_chat(user_id, chat_id)

    def get_chat(self, user_id: str, chat_id: str) -> ChatItem:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM chats WHERE chat_id = ? AND user_id = ?",
                (chat_id, user_id),
            ).fetchone()
            if not row:
                raise NotFoundError("Chat not found")
            doc_rows = self._conn.execute(
                "SELECT document_id FROM chat_documents WHERE chat_id = ? ORDER BY attached_at ASC",
                (chat_id,),
            ).fetchall()
        doc_ids = [r["document_id"] for r in doc_rows]
        if not doc_ids and row["document_id"] and row["document_id"] != "WEB":
            doc_ids = [row["document_id"]]
        return self._row_to_chat(row, doc_ids)

    def update_chat_documents(
        self,
        user_id: str,
        chat_id: str,
        document_id: Optional[str] = None,
        document_ids: Optional[list[str]] = None,
    ) -> ChatItem:
        self.get_chat(user_id, chat_id)
        attached = self._normalize_doc_ids(user_id, document_id=document_id, document_ids=document_ids)
        primary_doc = attached[0] if attached else "WEB"
        now = utc_now_iso()
        with self._lock:
            self._conn.execute("DELETE FROM chat_documents WHERE chat_id = ?", (chat_id,))
            for did in attached:
                self._conn.execute(
                    "INSERT OR IGNORE INTO chat_documents (chat_id, document_id, attached_at) VALUES (?, ?, ?)",
                    (chat_id, did, now),
                )
            self._conn.execute(
                "UPDATE chats SET document_id = ?, updated_at = ? WHERE chat_id = ? AND user_id = ?",
                (primary_doc, now, chat_id, user_id),
            )
            self._conn.commit()
        return self.get_chat(user_id, chat_id)

    def list_chats(self, user_id: str, document_id: Optional[str] = None) -> list[ChatItem]:
        with self._lock:
            if document_id is None:
                rows = self._conn.execute(
                    "SELECT * FROM chats WHERE user_id = ? ORDER BY updated_at DESC",
                    (user_id,),
                ).fetchall()
            elif document_id == "WEB":
                rows = self._conn.execute(
                    "SELECT * FROM chats WHERE user_id = ? AND document_id = 'WEB' ORDER BY updated_at DESC",
                    (user_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT DISTINCT c.* FROM chats c
                    LEFT JOIN chat_documents cd ON c.chat_id = cd.chat_id
                    WHERE c.user_id = ? AND (c.document_id = ? OR cd.document_id = ?)
                    ORDER BY c.updated_at DESC
                    """,
                    (user_id, document_id, document_id),
                ).fetchall()
            result: list[ChatItem] = []
            for row in rows:
                doc_rows = self._conn.execute(
                    "SELECT document_id FROM chat_documents WHERE chat_id = ? ORDER BY attached_at ASC",
                    (row["chat_id"],),
                ).fetchall()
                doc_ids = [r["document_id"] for r in doc_rows]
                if not doc_ids and row["document_id"] and row["document_id"] != "WEB":
                    doc_ids = [row["document_id"]]
                result.append(self._row_to_chat(row, doc_ids))
        return result

    def delete_chat(self, user_id: str, chat_id: str) -> None:
        self.get_chat(user_id, chat_id)
        with self._lock:
            self._conn.execute("DELETE FROM chat_documents WHERE chat_id = ?", (chat_id,))
            self._conn.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
            self._conn.execute("DELETE FROM chats WHERE chat_id = ? AND user_id = ?", (chat_id, user_id))
            self._conn.commit()

    def append_message(
        self,
        user_id: str,
        chat_id: str,
        message_id: str,
        role: str,
        text: str,
        citations: Optional[list[Citation]] = None,
        agent_used: Optional[str] = None,
        latency_ms: Optional[int] = None,
        token_count: Optional[int] = None,
    ) -> MessageItem:
        now = utc_now_iso()
        citations_json = json.dumps([c.model_dump() for c in (citations or [])])
        with self._lock:
            chat = self.get_chat(user_id, chat_id)
            self._conn.execute(
                """
                INSERT INTO messages
                (message_id, chat_id, role, text, citations_json, agent_used, latency_ms, token_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (message_id, chat_id, role, text, citations_json, agent_used, latency_ms, token_count, now),
            )
            new_title = chat.title
            if role == "user" and chat.messageCount == 0:
                clean = text.strip().replace("\n", " ")
                new_title = clean[:60] + ("..." if len(clean) > 60 else "")
            self._conn.execute(
                """
                UPDATE chats
                SET title = ?, updated_at = ?, message_count = message_count + 1
                WHERE chat_id = ? AND user_id = ?
                """,
                (new_title, now, chat_id, user_id),
            )
            self._conn.commit()
        return MessageItem(
            messageId=message_id,
            role=role,  # type: ignore[arg-type]
            text=text,
            citations=citations or [],
            agentUsed=agent_used,
            agentRoute=agent_used,
            latencyMs=latency_ms,
            tokenCount=token_count,
            createdAt=now,
        )

    def update_chat_summary(self, user_id: str, chat_id: str, summary: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE chats SET summary = ? WHERE chat_id = ? AND user_id = ?",
                (summary, chat_id, user_id),
            )
            self._conn.commit()

    def list_messages(
        self, user_id: str, chat_id: str, limit: Optional[int] = None
    ) -> list[MessageItem]:
        self.get_chat(user_id, chat_id)
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM messages WHERE chat_id = ? ORDER BY seq ASC",
                (chat_id,),
            ).fetchall()
        msgs = [self._row_to_message(r) for r in rows]
        if limit is not None and limit > 0:
            return msgs[-limit:]
        return msgs

    # ------------------------------------------------------------------
    # Evaluations
    # ------------------------------------------------------------------
    def save_eval_run(self, eval_run: EvalRunResult) -> None:
        metrics_json = eval_run.metrics.model_dump_json() if eval_run.metrics else None
        per_q_json = json.dumps([q.model_dump() for q in eval_run.perQuestion])
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO eval_runs (run_id, status, dataset_version, metrics_json, per_question_json, created_at, error)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    status = excluded.status,
                    metrics_json = excluded.metrics_json,
                    per_question_json = excluded.per_question_json,
                    error = excluded.error
                """,
                (
                    eval_run.runId,
                    eval_run.status,
                    eval_run.datasetVersion,
                    metrics_json,
                    per_q_json,
                    eval_run.createdAt,
                    eval_run.error,
                ),
            )
            self._conn.commit()

    def get_eval_run(self, run_id: str) -> EvalRunResult:
        with self._lock:
            if run_id == "latest":
                row = self._conn.execute(
                    "SELECT * FROM eval_runs ORDER BY created_at DESC LIMIT 1"
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT * FROM eval_runs WHERE run_id = ?", (run_id,)
                ).fetchone()
        if not row:
            raise NotFoundError("Evaluation run not found")
        metrics = EvalMetrics(**json.loads(row["metrics_json"])) if row["metrics_json"] else None
        per_q = [EvalPerQuestionResult(**q) for q in json.loads(row["per_question_json"])]
        return EvalRunResult(
            runId=row["run_id"],
            status=row["status"],
            datasetVersion=row["dataset_version"],
            metrics=metrics,
            perQuestion=per_q,
            createdAt=row["created_at"],
            error=row["error"],
        )

    # ------------------------------------------------------------------
    # Row mappers
    # ------------------------------------------------------------------
    @staticmethod
    def _row_to_doc(row: sqlite3.Row) -> DocumentItem:
        return DocumentItem(
            documentId=row["document_id"],
            filename=row["filename"],
            fileType=row["file_type"],
            status=row["status"],
            pages=int(row["pages"]),
            chunkCount=int(row["chunk_count"]),
            sizeBytes=int(row["size_bytes"]),
            createdAt=row["created_at"],
            error=row["error"],
            version=row["version"],
        )

    @staticmethod
    def _row_to_chat(row: sqlite3.Row, doc_ids: list[str]) -> ChatItem:
        return ChatItem(
            chatId=row["chat_id"],
            documentId=doc_ids[0] if doc_ids else (row["document_id"] or "WEB"),
            documentIds=doc_ids,
            title=row["title"],
            summary=row["summary"],
            messageCount=int(row["message_count"]),
            createdAt=row["created_at"],
            updatedAt=row["updated_at"],
        )

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> MessageItem:
        citations = [Citation(**c) for c in json.loads(row["citations_json"] or "[]")]
        return MessageItem(
            messageId=row["message_id"],
            role=row["role"],
            text=row["text"],
            citations=citations,
            agentUsed=row["agent_used"],
            agentRoute=row["agent_used"],
            latencyMs=row["latency_ms"],
            tokenCount=row["token_count"],
            createdAt=row["created_at"],
        )
