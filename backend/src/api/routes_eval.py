"""Evaluation trigger and result retrieval routes."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, BackgroundTasks, Depends

from api.deps import AuthUser, get_current_user, get_db, get_storage
from eval.handler import run_evaluation
from shared.db import QuickAnswerDB, utc_now_iso
from shared.errors import ForbiddenError
from shared.models import EvalRunRequest, EvalRunResult, EvalRunTriggerResponse
from shared.secrets import get_owner_emails
from shared.storage import LocalStorage

router = APIRouter(prefix="/api/eval", tags=["eval"])


def _require_owner(user: AuthUser) -> None:
    allowlist = get_owner_emails()
    if allowlist and user.email.lower() not in allowlist:
        raise ForbiddenError("Evaluation endpoints are restricted to configured owner emails.")


@router.post("/run", response_model=EvalRunTriggerResponse)
def trigger_eval_run(
    body: EvalRunRequest,
    background_tasks: BackgroundTasks,
    user: AuthUser = Depends(get_current_user),
    db: QuickAnswerDB = Depends(get_db),
    storage: LocalStorage = Depends(get_storage),
) -> EvalRunTriggerResponse:
    """Trigger the 30-question gold dataset evaluation harness in the background."""
    _require_owner(user)
    run_id = str(uuid.uuid4())
    db.save_eval_run(
        EvalRunResult(
            runId=run_id,
            status="RUNNING",
            datasetVersion=body.datasetVersion,
            createdAt=utc_now_iso(),
        )
    )
    background_tasks.add_task(
        run_evaluation,
        run_id=run_id,
        dataset_version=body.datasetVersion,
        db=db,
        storage=storage,
        persist=True,
    )
    return EvalRunTriggerResponse(runId=run_id, status="RUNNING")


@router.get("/runs/{run_id}", response_model=EvalRunResult)
def get_eval_run(
    run_id: str,
    user: AuthUser = Depends(get_current_user),
    db: QuickAnswerDB = Depends(get_db),
) -> EvalRunResult:
    """Return metrics and per-question results for an eval run (or 'latest')."""
    _require_owner(user)
    return db.get_eval_run(run_id)
