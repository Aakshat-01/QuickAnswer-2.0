"""Local filesystem storage for uploaded files, NumPy embeddings, chunks, and eval reports."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Optional

from shared.errors import NotFoundError


class LocalStorage:
    """Manages uploaded user files and derived RAG vector artifacts on local disk."""

    def __init__(self, base_dir: Optional[str | Path] = None) -> None:
        default_dir = Path(__file__).resolve().parents[2] / "data"
        self.base_dir = Path(base_dir or os.environ.get("DATA_DIR", str(default_dir)))
        self.uploads_dir = self.base_dir / "uploads"
        self.vectors_dir = self.base_dir / "vectors"
        self.eval_dir = self.base_dir / "eval"

    def save_upload(self, user_id: str, document_id: str, filename: str, content: bytes) -> str:
        """Persist an uploaded file safely and return its relative storage key."""
        safe_name = Path(filename).name or f"{document_id}.bin"
        rel_key = f"{user_id}/{document_id}/{safe_name}"
        target = self.uploads_dir / user_id / document_id / safe_name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        return rel_key

    def read_upload_bytes(self, rel_key: str) -> bytes:
        target = self.uploads_dir / rel_key
        if not target.exists():
            raise NotFoundError("Uploaded file not found on disk")
        return target.read_bytes()

    def put_vector_object(self, key: str, body: bytes, content_type: str = "") -> None:
        del content_type
        if key.startswith("eval/"):
            target = self.base_dir / key
        else:
            target = self.vectors_dir / key
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(body)

    def get_vector_object(self, key: str) -> bytes:
        target = (self.base_dir / key) if key.startswith("eval/") else (self.vectors_dir / key)
        if not target.exists():
            raise NotFoundError(f"Vector artifact not found: {key}")
        return target.read_bytes()

    def delete_document_and_vectors(
        self, user_id: str, document_id: str, storage_key: Optional[str] = None
    ) -> None:
        """Delete raw uploaded file and derived embeddings/chunks cleanly."""
        if storage_key:
            upload_file = self.uploads_dir / storage_key
            if upload_file.exists():
                upload_file.unlink()
        upload_dir = self.uploads_dir / user_id / document_id
        if upload_dir.exists():
            shutil.rmtree(upload_dir, ignore_errors=True)
        vec_dir = self.vectors_dir / user_id / document_id
        if vec_dir.exists():
            shutil.rmtree(vec_dir, ignore_errors=True)
