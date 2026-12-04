"""File upload, listing, status detail, and cascade deletion routes."""

from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, UploadFile

from api.deps import AuthUser, get_current_user, get_db, get_storage
from chat.retrieval import ensure_document_vectors_current
from ingestion.extract import detect_file_type
from ingestion.handler import process_ingestion_job
from shared.db import QuickAnswerDB
from shared.errors import NotFoundError, ValidationError
from shared.logging import get_logger, log_event
from shared.models import DocumentItem, DocumentListResponse, DocumentStatus
from shared.storage import LocalStorage

router = APIRouter(prefix="/api/documents", tags=["documents"])
logger = get_logger("quickanswer.api.documents")

MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB limit per spec §8
_BINARY_BLOCKED_EXTS = {
    "exe",
    "dll",
    "so",
    "dylib",
    "bin",
    "png",
    "jpg",
    "jpeg",
    "gif",
    "webp",
    "mp3",
    "mp4",
    "mov",
    "avi",
    "zip",
    "tar",
    "gz",
    "7z",
    "rar",
}


@router.post("/upload", response_model=DocumentItem)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    user: AuthUser = Depends(get_current_user),
    db: QuickAnswerDB = Depends(get_db),
    storage: LocalStorage = Depends(get_storage),
) -> DocumentItem:
    """Upload any supported file (PDF, DOCX, XLSX, CSV, HTML, code, text) and index it for RAG."""
    filename = Path(file.filename or "upload.txt").name
    file_type = detect_file_type(filename)
    if file_type in _BINARY_BLOCKED_EXTS:
        raise ValidationError(
            f"Unsupported binary file type '.{file_type}'. Upload PDF, DOCX, XLSX, CSV, HTML, code, or text files."
        )

    content = await file.read()
    size_bytes = len(content)
    if size_bytes <= 0:
        raise ValidationError("Uploaded file is empty.")
    if size_bytes > MAX_FILE_BYTES:
        raise ValidationError("Uploaded file exceeds the 10 MB size limit.")

    # Quick sanity check for PDFs or raw binary blobs
    if file_type not in ("pdf", "docx", "xlsx") and b"\x00" in content[:4096]:
        raise ValidationError("Binary files without extractable text are not supported.")

    document_id = str(uuid.uuid4())
    storage_key = storage.save_upload(user.user_id, document_id, filename, content)
    doc = db.create_queued_document(
        user_id=user.user_id,
        document_id=document_id,
        filename=filename,
        file_type=file_type,
        storage_key=storage_key,
        size_bytes=size_bytes,
    )

    background_tasks.add_task(
        process_ingestion_job,
        user_id=user.user_id,
        document_id=document_id,
        filename=filename,
        storage_key=storage_key,
        db=db,
        storage=storage,
    )
    log_event(
        logger,
        "document_uploaded_queued",
        userId=user.user_id,
        documentId=document_id,
        filename=filename,
        fileType=file_type,
    )
    return doc


@router.get("", response_model=DocumentListResponse)
def list_documents(
    user: AuthUser = Depends(get_current_user),
    db: QuickAnswerDB = Depends(get_db),
    storage: LocalStorage = Depends(get_storage),
) -> DocumentListResponse:
    """List the caller's uploaded files, self-healing any stale-dimension vectors."""
    docs = db.list_documents(user.user_id)
    for doc in docs:
        if doc.status == DocumentStatus.READY.value:
            try:
                ensure_document_vectors_current(
                    user_id=user.user_id,
                    document_id=doc.documentId,
                    version=doc.version or "latest",
                    storage=storage,
                    db=db,
                )
            except NotFoundError:
                pass
            except ValidationError as exc:
                doc.status = DocumentStatus.FAILED.value
                doc.error = exc.message
    return DocumentListResponse(documents=docs)


@router.get("/{document_id}", response_model=DocumentItem)
def get_document(
    document_id: str,
    user: AuthUser = Depends(get_current_user),
    db: QuickAnswerDB = Depends(get_db),
) -> DocumentItem:
    """Return file metadata and processing status (404 if owned by another user)."""
    return db.get_document(user.user_id, document_id)


@router.delete("/{document_id}")
def delete_document(
    document_id: str,
    user: AuthUser = Depends(get_current_user),
    db: QuickAnswerDB = Depends(get_db),
    storage: LocalStorage = Depends(get_storage),
) -> dict[str, bool]:
    """Delete raw file, derived vectors, and all chats/messages for this document."""
    deleted_info = db.delete_document_cascade(user.user_id, document_id)
    storage.delete_document_and_vectors(
        user_id=user.user_id,
        document_id=document_id,
        storage_key=deleted_info["storageKey"],
    )
    log_event(
        logger,
        "document_deleted",
        userId=user.user_id,
        documentId=document_id,
        deletedChats=len(deleted_info["chatIds"]),
    )
    return {"deleted": True}
