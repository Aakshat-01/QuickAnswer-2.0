"""Authentication utilities: bcrypt (cost 12) password hashing, PyJWT 30m access & rotating refresh tokens."""

from __future__ import annotations

import hashlib
import os
import secrets
import time
from pathlib import Path
from typing import Any

import bcrypt
import jwt

from shared.errors import UnauthorizedError

ACCESS_TOKEN_EXPIRE_SECONDS = 30 * 60  # 30 minutes
REFRESH_TOKEN_EXPIRE_SECONDS = 7 * 24 * 3600  # 7 days
BCRYPT_ROUNDS = 12


def _get_secret_key() -> str:
    env_secret = (os.environ.get("SECRET_KEY") or os.environ.get("JWT_SECRET") or "").strip()
    if env_secret:
        return env_secret

    data_dir = Path(os.environ.get("DATA_DIR", str(Path(__file__).resolve().parents[2] / "data")))
    secret_file = data_dir / ".jwt_secret"
    if secret_file.exists():
        return secret_file.read_text(encoding="utf-8").strip()
    data_dir.mkdir(parents=True, exist_ok=True)
    generated = secrets.token_hex(32)
    secret_file.write_text(generated, encoding="utf-8")
    return generated


def hash_password(password: str) -> str:
    """Hash a password using bcrypt with cost factor 12."""
    hashed = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt(rounds=BCRYPT_ROUNDS))
    return hashed.decode("utf-8")


def verify_password(password: str, expected_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    if not expected_hash or not expected_hash.startswith("$2"):
        return False
    try:
        return bcrypt.checkpw(password.encode("utf-8"), expected_hash.encode("utf-8"))
    except ValueError:
        return False


def create_access_token(user_id: str, email: str, name: str = "") -> str:
    """Mint a 30-minute HS256 JWT access token using PyJWT."""
    now = int(time.time())
    payload = {
        "sub": user_id,
        "email": email,
        "name": name,
        "type": "access",
        "iat": now,
        "exp": now + ACCESS_TOKEN_EXPIRE_SECONDS,
    }
    return jwt.encode(payload, _get_secret_key(), algorithm="HS256")


def verify_access_token(token: str) -> dict[str, Any]:
    """Validate HS256 JWT access token signature and expiration."""
    if not token:
        raise UnauthorizedError("Missing authentication token")
    try:
        claims = jwt.decode(token, _get_secret_key(), algorithms=["HS256"])
    except jwt.ExpiredSignatureError as exc:
        raise UnauthorizedError("Session expired. Please refresh or sign in again.") from exc
    except jwt.InvalidTokenError as exc:
        raise UnauthorizedError("Invalid authentication token") from exc

    if claims.get("type") != "access" or not claims.get("sub"):
        raise UnauthorizedError("Invalid access token claims")
    return claims


def generate_refresh_token() -> tuple[str, str, int]:
    """Generate an opaque refresh token, its SHA-256 DB hash, and expiry unix timestamp."""
    raw = secrets.token_urlsafe(48)
    return raw, hash_refresh_token(raw), int(time.time()) + REFRESH_TOKEN_EXPIRE_SECONDS


def hash_refresh_token(raw_token: str) -> str:
    """Hash refresh tokens with SHA-256 before storing in the database."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
