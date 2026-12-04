"""FastAPI full-stack server: REST APIs + SSE streaming + optional static SPA serving."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from api.routes_auth import router as auth_router
from api.routes_chats import router as chats_router
from api.routes_documents import router as documents_router
from api.routes_eval import router as eval_router
from shared.errors import AppError
from shared.logging import get_logger
from shared.secrets import get_param

logger = get_logger("quickanswer.api")


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    app = FastAPI(title="QuickAnswer 2.0", version="2.0.0")

    raw_origins = os.environ.get(
        "ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000",
    )
    origins = [o.strip() for o in raw_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    @app.exception_handler(AppError)
    async def handle_app_error(_request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.message, "code": exc.code},
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled API error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"error": "An unexpected error occurred. Please try again.", "code": "INTERNAL_ERROR"},
        )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "groqConfigured": bool(get_param("groq-api-key")),
            "geminiConfigured": bool(get_param("gemini-api-key")),
            "serperConfigured": bool(
                get_param("google-serper-api-key") or get_param("serper-api-key")
            ),
        }

    app.include_router(auth_router)
    app.include_router(documents_router)
    app.include_router(chats_router)
    app.include_router(eval_router)

    # Serve built React SPA if frontend/dist exists (single-command production mode)
    dist_dir = Path(__file__).resolve().parents[3] / "frontend" / "dist"
    if dist_dir.exists() and (dist_dir / "index.html").exists():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        async def serve_spa(full_path: str):
            candidate = dist_dir / full_path
            if full_path and candidate.exists() and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(dist_dir / "index.html")

    return app


app = create_app()
