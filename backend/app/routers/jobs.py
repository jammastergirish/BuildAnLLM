"""The one training job, whichever page started it.

Pages ask here on load so they can reattach to a run after a reload, and
the header uses it to show what is training.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from backend.app.core import state
from backend.app.core.demo import block_if_demo

router = APIRouter(prefix="/api/jobs")

# Which page shows each kind of job.
PAGE_FOR_KIND = {"pretrain": "/pretrain", "finetune": "/finetune", "rl": "/rl"}


def _describe(job: Any) -> Optional[Dict[str, Any]]:
    if job is None:
        return None
    return {**job.summary(), "active": job.is_active, "page": PAGE_FOR_KIND.get(job.kind)}


@router.get("/active")
def active_job() -> dict:
    """The job that is running or paused, if any."""
    return {"job": _describe(state.active_jobs.active())}


@router.get("/current")
def current_job() -> dict:
    """The job a page should show: active, or finished and not yet cleared."""
    return {"job": _describe(state.active_jobs.current())}


class StopRequest(BaseModel):
    job_id: Optional[str] = None


@router.post("/stop", dependencies=[Depends(block_if_demo)])
def stop_current_job(request: StopRequest = StopRequest()) -> dict:
    """End the current job's training thread, free its model and clear it.

    Pass job_id to stop only that job, so a stale page can't stop a newer one.
    """
    summary = state.active_jobs.stop(request.job_id)
    return {"stopped": summary}
