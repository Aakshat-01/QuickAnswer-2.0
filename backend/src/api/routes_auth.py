"""Email + password signup, login, rotating refresh token, and logout endpoints."""

from __future__ import annotations

import re
import time
from typing import Optional

from fastapi import APIRouter, Depends, Header

from api.deps import AuthUser, get_current_user, get_db
from shared.auth import (
    ACCESS_TOKEN_EXPIRE_SECONDS,
    create_access_token,
    generate_refresh_token,
    hash_password,
    hash_refresh_token,
    verify_access_token,
    verify_password,
)
from shared.db import QuickAnswerDB
from shared.errors import UnauthorizedError, ValidationError
from shared.models import (
    AuthResponse,
    LoginRequest,
    LogoutRequest,
    RefreshRequest,
    RegisterRequest,
    UserProfile,
)

router = APIRouter(prefix="/api/auth", tags=["auth"])
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _issue_session(db: QuickAnswerDB, user: UserProfile) -> AuthResponse:
    access = create_access_token(user.userId, user.email, user.name)
    raw_refresh, refresh_hash, refresh_exp = generate_refresh_token()
    db.store_refresh_token(refresh_hash, user.userId, refresh_exp)
    return AuthResponse(
        token=access,
        refreshToken=raw_refresh,
        tokenType="bearer",
        expiresIn=ACCESS_TOKEN_EXPIRE_SECONDS,
        user=user,
    )


@router.post("/register", response_model=AuthResponse)
def register(body: RegisterRequest, db: QuickAnswerDB = Depends(get_db)) -> AuthResponse:
    """Create a new user with bcrypt (cost 12) password hash and issue access + refresh tokens."""
    email = body.email.strip().lower()
    if not _EMAIL_RE.match(email):
        raise ValidationError("Please enter a valid email address.")
    if len(body.password) < 8:
        raise ValidationError("Password must be at least 8 characters long.")

    pw_hash = hash_password(body.password)
    user = db.create_user(email=email, password_hash=pw_hash, salt="", name=body.name)
    return _issue_session(db, user)


@router.post("/login", response_model=AuthResponse)
def login(body: LoginRequest, db: QuickAnswerDB = Depends(get_db)) -> AuthResponse:
    """Authenticate email + password and issue 30m access + rotating refresh tokens."""
    row = db.get_user_auth_by_email(body.email)
    if not row or not verify_password(body.password, row["password_hash"]):
        raise UnauthorizedError("Invalid email or password.")

    user = UserProfile(
        userId=row["user_id"],
        email=row["email"],
        name=row["name"],
        dailyCap=int(row["daily_cap"]),
    )
    return _issue_session(db, user)


@router.post("/refresh", response_model=AuthResponse)
def refresh(body: RefreshRequest, db: QuickAnswerDB = Depends(get_db)) -> AuthResponse:
    """Rotate a refresh token: invalidate the old token and issue a fresh token pair."""
    token_hash = hash_refresh_token(body.refreshToken)
    row = db.get_refresh_token(token_hash)
    if not row:
        raise UnauthorizedError("Invalid refresh token.")

    if int(row["revoked"]) == 1:
        # Refresh token reuse detected — revoke all active sessions for safety
        db.revoke_all_user_refresh_tokens(row["user_id"])
        raise UnauthorizedError("Refresh token has already been used or revoked.")

    if int(row["expires_at"]) < int(time.time()):
        db.revoke_refresh_token(token_hash)
        raise UnauthorizedError("Refresh token expired. Please sign in again.")

    db.revoke_refresh_token(token_hash)
    user = db.get_user_profile(row["user_id"])
    return _issue_session(db, user)


@router.post("/logout")
def logout(
    body: Optional[LogoutRequest] = None,
    authorization: Optional[str] = Header(default=None),
    db: QuickAnswerDB = Depends(get_db),
) -> dict[str, bool]:
    """Invalidate the caller's refresh token (and/or all sessions for the access token)."""
    if body and body.refreshToken:
        db.revoke_refresh_token(hash_refresh_token(body.refreshToken))
        return {"loggedOut": True}

    if authorization and authorization.lower().startswith("bearer "):
        claims = verify_access_token(authorization.split(" ", 1)[1].strip())
        db.revoke_all_user_refresh_tokens(claims["sub"])
        return {"loggedOut": True}

    raise UnauthorizedError("Provide refreshToken or Bearer access token to log out.")


@router.get("/me", response_model=UserProfile)
def me(
    user: AuthUser = Depends(get_current_user),
    db: QuickAnswerDB = Depends(get_db),
) -> UserProfile:
    """Return the authenticated user's profile."""
    return db.get_user_profile(user.user_id)
