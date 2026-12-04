"""Local environment configuration loader (.env + process environment)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Load .env from repo root or backend/ if present (no-op in tests if missing)
_ROOT_ENV = Path(__file__).resolve().parents[3] / ".env"
_BACKEND_ENV = Path(__file__).resolve().parents[2] / ".env"
if _ROOT_ENV.exists():
    load_dotenv(_ROOT_ENV, override=False)
elif _BACKEND_ENV.exists():
    load_dotenv(_BACKEND_ENV, override=False)


def clear_secret_cache() -> None:
    """Kept for API compatibility in tests."""


def get_param(name: str, default: Optional[str] = None, decrypt: bool = True) -> Optional[str]:
    """Read configuration from environment variables (e.g. `groq-api-key` -> `GROQ_API_KEY`)."""
    del decrypt
    env_key = name.rsplit("/", 1)[-1].upper().replace("-", "_")
    val = os.environ.get(env_key)
    if val is not None and val != "":
        return val
    return default


def get_owner_emails() -> set[str]:
    """Return emails authorized for the owner-only evaluation dashboard."""
    raw = os.environ.get("OWNER_EMAILS", "")
    return {item.strip().lower() for item in raw.split(",") if item.strip()}
