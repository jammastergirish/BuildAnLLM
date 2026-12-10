"""Server-sent event streams for training jobs."""

from __future__ import annotations

import json
from typing import Any, Dict, Iterator

from fastapi import HTTPException

from backend.app.core import state
from backend.app.core.active import ActiveJobConflict
from backend.app.core.jobs import FINISHED_STATUSES, EventHub, TrainingJob


def format_sse(event: str, data: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def job_event_stream(job: TrainingJob) -> Iterator[str]:
    """Everything so far as one "snapshot" event, then live events.

    A page that reloads or reconnects gets the full history again, so it can
    rebuild the loss curve, evaluations and samples from step 0.
    """
    queue, snapshot = job.subscribe()
    try:
        yield format_sse("snapshot", snapshot)
        while True:
            if job.status in FINISHED_STATUSES and queue.empty():
                yield format_sse("done", job.summary())
                break
            event = EventHub.get(queue, timeout=1.0)
            if event is None:
                yield ": ping\n\n"
                continue
            yield format_sse(event.event, event.data)
            if event.event in {"done", "error"}:
                break
    finally:
        job.events.unsubscribe(queue)


def ensure_no_active_job() -> None:
    """Refuse with 409 if a job is already running or paused."""
    try:
        state.active_jobs.ensure_free()
    except ActiveJobConflict as exc:
        raise HTTPException(status_code=409, detail=exc.detail()) from exc


def claim_or_409(job: Any) -> None:
    """Make `job` the one active job, or free it and refuse with 409."""
    try:
        state.active_jobs.claim(job)
    except ActiveJobConflict as exc:
        job.shutdown()
        raise HTTPException(status_code=409, detail=exc.detail()) from exc


def sample_now(job: Any) -> Dict[str, Any]:
    """Write a sample from the job's model now. Waits for the current step to finish."""
    if job.sample_settings is None:
        raise HTTPException(status_code=400, detail="This job was started without live samples")
    if job.trainer is None:
        raise HTTPException(status_code=400, detail="Job was stopped")
    return job.sample_now()


def stop_job(job: Any) -> Dict[str, Any]:
    """End a job's training thread and free its model."""
    summary = state.active_jobs.stop(job.job_id)
    if summary is None:  # not the current job (e.g. an old one); stop it directly
        job.shutdown()
        summary = job.summary()
    return summary
