"""Chat turn runner invoked by FastAPI WebSocket streaming."""

from __future__ import annotations

import os
import time
import uuid
from typing import Any, Callable

from chat.agents import maybe_update_summary
from chat.graph import build_chat_graph
from shared.db import QuickAnswerDB
from shared.llm import LLMClient
from shared.logging import get_logger, log_event
from shared.models import DocumentStatus
from shared.storage import LocalStorage

logger = get_logger("quickanswer.chat")


def process_send_message(
    user_id: str,
    chat_id: str,
    question: str,
    send_frame: Callable[[dict[str, Any]], None],
    db: QuickAnswerDB | None = None,
    storage: LocalStorage | None = None,
    llm_client: LLMClient | None = None,
) -> dict[str, Any]:
    """Execute one chat turn: cap check, LangGraph streaming, persistence, summary refresh."""
    db = db or QuickAnswerDB()
    storage = storage or LocalStorage()
    llm_client = llm_client or LLMClient()

    question = question.strip()
    if not question:
        send_frame({"type": "error", "message": "Question cannot be empty."})
        return {"statusCode": 400}

    start_ms = time.monotonic()
    chat = db.get_chat(user_id, chat_id)

    doc_ids = list(chat.documentIds)
    if not doc_ids and chat.documentId and chat.documentId != "WEB":
        doc_ids = [chat.documentId]

    doc_versions: dict[str, str] = {}
    doc_filenames: dict[str, str] = {}
    for did in doc_ids:
        doc = db.get_document(user_id, did)
        if doc.status != DocumentStatus.READY.value:
            send_frame(
                {
                    "type": "error",
                    "message": f"File '{doc.filename}' is not ready yet (current status: {doc.status}).",
                }
            )
            return {"statusCode": 400}
        doc_versions[did] = doc.version or "latest"
        doc_filenames[did] = doc.filename

    profile = db.get_user_profile(user_id)
    daily_cap = int(profile.dailyCap or os.environ.get("DAILY_QUESTION_CAP", "50"))
    db.increment_usage_or_raise(user_id, daily_cap=daily_cap)

    recent_msgs = db.list_messages(user_id, chat_id, limit=10)
    history_dicts = [{"role": m.role, "text": m.text} for m in recent_msgs]

    def on_token(text: str) -> None:
        send_frame({"type": "token", "text": text})

    def on_reset() -> None:
        send_frame({"type": "replace", "text": ""})

    graph = build_chat_graph(
        llm_client=llm_client,
        storage=storage,
        stream_cb=on_token,
        reset_cb=on_reset,
    )
    final_state = graph.invoke(
        {
            "user_id": user_id,
            "chat_id": chat_id,
            "document_id": doc_ids[0] if doc_ids else None,
            "document_ids": doc_ids,
            "document_version": doc_versions.get(doc_ids[0], "latest") if doc_ids else "latest",
            "document_versions": doc_versions,
            "document_filenames": doc_filenames,
            "question": question,
            "history": history_dicts,
            "summary": chat.summary,
            "retry_count": 0,
            "token_count": 0,
            "would_be_cost_usd": 0.0,
        }
    )

    latency_ms = int((time.monotonic() - start_ms) * 1000)
    answer = final_state.get("answer", "")
    citations = final_state.get("citations", [])
    agent_used = final_state.get("route", "DOC_QA")
    token_count = int(final_state.get("token_count", 0))

    user_msg_id = str(uuid.uuid4())
    assistant_msg_id = str(uuid.uuid4())
    db.append_message(user_id=user_id, chat_id=chat_id, message_id=user_msg_id, role="user", text=question)
    db.append_message(
        user_id=user_id,
        chat_id=chat_id,
        message_id=assistant_msg_id,
        role="assistant",
        text=answer,
        citations=citations,
        agent_used=agent_used,
        latency_ms=latency_ms,
        token_count=token_count,
    )

    new_msg_count = chat.messageCount + 2
    if new_msg_count >= 10 and new_msg_count % 10 == 0:
        updated_history = history_dicts + [
            {"role": "user", "text": question},
            {"role": "assistant", "text": answer},
        ]
        try:
            new_summary = maybe_update_summary(chat.summary, updated_history[-10:], llm_client)
            db.update_chat_summary(user_id, chat_id, new_summary)
        except Exception as exc:
            logger.warning("Failed to refresh chat summary: %s", exc)

    citation_dicts = [c.model_dump() for c in citations]
    send_frame(
        {
            "type": "done",
            "messageId": assistant_msg_id,
            "text": answer,
            "citations": citation_dicts,
            "agentUsed": agent_used,
            "agentRoute": agent_used,
            "latencyMs": latency_ms,
        }
    )
    log_event(
        logger,
        "chat_turn_completed",
        userId=user_id,
        chatId=chat_id,
        agentUsed=agent_used,
        retrievalPath=final_state.get("retrieval_path"),
        latencyMs=latency_ms,
        citations=len(citation_dicts),
    )
    return {"statusCode": 200}
