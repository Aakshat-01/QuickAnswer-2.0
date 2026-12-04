"""Pydantic schemas shared across API, Ingestion, Chat, and Eval modules."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class DocumentStatus(str, Enum):
    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    READY = "READY"
    FAILED = "FAILED"


class AgentRoute(str, Enum):
    DOC_QA = "DOC_QA"
    WEB_QA = "WEB_QA"
    REPORT = "REPORT"
    CHITCHAT = "CHITCHAT"


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=8, max_length=128)
    name: str = Field(default="", max_length=100)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=1, max_length=128)


class RefreshRequest(BaseModel):
    refreshToken: str = Field(..., min_length=10)


class LogoutRequest(BaseModel):
    refreshToken: Optional[str] = None


class UserProfile(BaseModel):
    userId: str
    email: str
    name: str = ""
    dailyCap: int = 50


class AuthResponse(BaseModel):
    token: str
    refreshToken: str
    tokenType: str = "bearer"
    expiresIn: int = 1800
    user: UserProfile


class Citation(BaseModel):
    """A source citation attached to an assistant answer."""

    index: int
    filename: Optional[str] = None
    documentId: Optional[str] = None
    page: Optional[int] = None
    section: Optional[str] = None
    chunkId: Optional[str] = None
    excerpt: str = ""
    url: Optional[str] = None
    title: Optional[str] = None
    score: Optional[float] = None


class DocumentItem(BaseModel):
    documentId: str
    filename: str
    fileType: str = "pdf"
    status: str
    pages: int = 0
    chunkCount: int = 0
    sizeBytes: int = 0
    createdAt: str
    error: Optional[str] = None
    version: Optional[str] = None


class DocumentListResponse(BaseModel):
    documents: list[DocumentItem]


class CreateChatRequest(BaseModel):
    documentId: Optional[str] = None
    documentIds: Optional[list[str]] = None


class ChatMessageInput(BaseModel):
    question: str = Field(..., min_length=1, max_length=8000)


class ChatItem(BaseModel):
    chatId: str
    documentId: str  # Primary doc UUID or "WEB" (backward compat)
    documentIds: list[str] = Field(default_factory=list)
    title: str
    summary: str = ""
    messageCount: int = 0
    createdAt: str
    updatedAt: str


class CreateChatResponse(BaseModel):
    chatId: str


class ChatListResponse(BaseModel):
    chats: list[ChatItem]


class MessageItem(BaseModel):
    messageId: str
    role: Literal["user", "assistant"]
    text: str
    citations: list[Citation] = Field(default_factory=list)
    agentUsed: Optional[str] = None
    agentRoute: Optional[str] = None
    latencyMs: Optional[int] = None
    tokenCount: Optional[int] = None
    createdAt: str


class MessageListResponse(BaseModel):
    messages: list[MessageItem]


class UsageResponse(BaseModel):
    questionsToday: int
    dailyCap: int


class EvalRunRequest(BaseModel):
    datasetVersion: str = "v1"


class EvalRunTriggerResponse(BaseModel):
    runId: str
    status: str


class EvalPerQuestionResult(BaseModel):
    document: str
    question: str
    type: str
    expectedPages: list[int] = Field(default_factory=list)
    retrievedPages: list[int] = Field(default_factory=list)
    citedPages: list[int] = Field(default_factory=list)
    answer: str = ""
    recallHit: Optional[bool] = None
    citationAccuracy: Optional[float] = None
    groundedness: Optional[int] = None
    refusalCorrect: Optional[bool] = None
    latencyMs: int = 0
    wouldBeCostUsd: float = 0.0
    passed: bool = False


class EvalMetrics(BaseModel):
    retrievalRecallAt5: float
    citationAccuracy: float
    groundedness: float
    refusalAccuracy: float
    p50LatencyMs: float
    p95LatencyMs: float
    avgWouldBeCostUsd: float
    actualCostInr: float = 0.0
    totalQuestions: int = 0


class EvalRunResult(BaseModel):
    runId: str
    status: str
    datasetVersion: str
    metrics: Optional[EvalMetrics] = None
    perQuestion: list[EvalPerQuestionResult] = Field(default_factory=list)
    createdAt: str
    error: Optional[str] = None
    extra: dict[str, Any] = Field(default_factory=dict)
