"""Chat sessions, multi-file attachments, message history, SSE streaming, and usage routes."""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any, Optional

from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse

from api.deps import AuthUser, get_current_user, get_db, get_storage
from chat.handler import process_send_message
from shared.db import QuickAnswerDB
from shared.errors import AppError
from shared.logging import get_logger
from shared.models import (
    ChatItem,
    ChatListResponse,
    ChatMessageInput,
    CreateChatRequest,
    CreateChatResponse,
    MessageListResponse,
    UsageResponse,
)
from shared.storage import LocalStorage

router = APIRouter(tags=["chats"])
logger = get_logger("quickanswer.api.chats")


@router.post("/api/chats", response_model=CreateChatResponse)
def create_chat(
    body: CreateChatRequest,
    user: AuthUser = Depends(get_current_user),
    db: QuickAnswerDB = Depends(get_db),
) -> CreateChatResponse:
    """Create a chat scoped to zero, one, or multiple files."""
    chat_id = str(uuid.uuid4())
    chat = db.create_chat(
        user_id=user.user_id,
        chat_id=chat_id,
        document_id=body.documentId,
        document_ids=body.documentIds,
    )
    return CreateChatResponse(chatId=chat.chatId)


@router.patch("/api/chats/{chat_id}", response_model=ChatItem)
def update_chat_file(
    chat_id: str,
    body: CreateChatRequest,
    user: AuthUser = Depends(get_current_user),
    db: QuickAnswerDB = Depends(get_db),
) -> ChatItem:
    """Attach or switch the active file(s) for an existing chat session."""
    return db.update_chat_documents(
        user_id=user.user_id,
        chat_id=chat_id,
        document_id=body.documentId,
        document_ids=body.documentIds,
    )


@router.get("/api/chats", response_model=ChatListResponse)
def list_chats(
    documentId: Optional[str] = Query(default=None),
    user: AuthUser = Depends(get_current_user),
    db: QuickAnswerDB = Depends(get_db),
) -> ChatListResponse:
    """List caller's chats (all if documentId omitted, or filtered by documentId/WEB)."""
    chats = db.list_chats(user_id=user.user_id, document_id=documentId)
    return ChatListResponse(chats=chats)


@router.get("/api/chats/{chat_id}/messages", response_model=MessageListResponse)
def list_messages(
    chat_id: str,
    user: AuthUser = Depends(get_current_user),
    db: QuickAnswerDB = Depends(get_db),
) -> MessageListResponse:
    """List messages in a chat oldest-first, including citations."""
    messages = db.list_messages(user_id=user.user_id, chat_id=chat_id)
    return MessageListResponse(messages=messages)


@router.post("/api/chats/{chat_id}/messages")
async def stream_chat_message(
    chat_id: str,
    body: ChatMessageInput,
    user: AuthUser = Depends(get_current_user),
    db: QuickAnswerDB = Depends(get_db),
    storage: LocalStorage = Depends(get_storage),
) -> StreamingResponse:
    """Stream an assistant response over Server-Sent Events (token -> done | error)."""
    # Verify ownership before opening the SSE stream so 404 returns a proper HTTP error
    db.get_chat(user.user_id, chat_id)

    async def event_generator():
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        def send_frame(frame: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, frame)

        async def run_turn() -> None:
            try:
                await asyncio.to_thread(
                    process_send_message,
                    user_id=user.user_id,
                    chat_id=chat_id,
                    question=body.question,
                    send_frame=send_frame,
                    db=db,
                    storage=storage,
                )
            except AppError as exc:
                send_frame({"type": "error", "message": exc.message})
            except Exception as exc:
                logger.exception("SSE chat turn failed: %s", exc)
                send_frame(
                    {
                        "type": "error",
                        "message": "Unable to generate an answer. Check your API keys and retry.",
                    }
                )
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        turn_task = asyncio.create_task(run_turn())
        try:
            while True:
                frame = await queue.get()
                if frame is None:
                    break
                ev_name = frame.get("type", "message")
                yield f"event: {ev_name}\ndata: {json.dumps(frame)}\n\n"
        finally:
            if not turn_task.done():
                turn_task.cancel()
            await asyncio.gather(turn_task, return_exceptions=True)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.delete("/api/chats/{chat_id}")
def delete_chat(
    chat_id: str,
    user: AuthUser = Depends(get_current_user),
    db: QuickAnswerDB = Depends(get_db),
) -> dict[str, bool]:
    """Delete a chat and all of its messages."""
    db.delete_chat(user_id=user.user_id, chat_id=chat_id)
    return {"deleted": True}


@router.get("/api/usage", response_model=UsageResponse)
def get_usage(
    user: AuthUser = Depends(get_current_user),
    db: QuickAnswerDB = Depends(get_db),
) -> UsageResponse:
    """Return today's question count and configured daily cap."""
    questions_today, daily_cap = db.get_usage(user.user_id)
    return UsageResponse(questionsToday=questions_today, dailyCap=daily_cap)
