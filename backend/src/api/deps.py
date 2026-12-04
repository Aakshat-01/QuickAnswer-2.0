"""FastAPI dependencies for local JWT authentication, SQLite DB, and file storage."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

from fastapi import Depends, Header

from shared.auth import verify_access_token
from shared.db import QuickAnswerDB
from shared.errors import UnauthorizedError
from shared.storage import LocalStorage


@dataclass(frozen=True)
class AuthUser:
    user_id: str
    email: str = ""
    name: str = ""


@lru_cache(maxsize=1)
def get_db() -> QuickAnswerDB:
    return QuickAnswerDB()


@lru_cache(maxsize=1)
def get_storage() -> LocalStorage:
    return LocalStorage()


def reset_singletons() -> None:
    """Clear cached DB/storage singletons (used by tests with temp DATA_DIR)."""
    if get_db.cache_info().currsize:
        try:
            get_db().close()
        except Exception:
            pass
    get_db.cache_clear()
    get_storage.cache_clear()


def get_current_user(
    authorization: Optional[str] = Header(default=None),
    db: QuickAnswerDB = Depends(get_db),
) -> AuthUser:
    """Validate Bearer JWT token and load caller profile."""
    if not authorization or not authorization.lower().startswith("bearer "):
        raise UnauthorizedError("Missing or invalid Authorization Bearer token")

    token = authorization.split(" ", 1)[1].strip()
    claims = verify_access_token(token)
    user_id = claims["sub"]
    profile = db.get_user_profile(user_id)
    return AuthUser(user_id=profile.userId, email=profile.email, name=profile.name)
