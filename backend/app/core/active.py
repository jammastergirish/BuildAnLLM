"""At most one training job at a time, across pre-training, SFT and RL.

Two jobs on one machine each run at a fraction of normal speed, so the
backend refuses to start a second while one is running or paused. The
current job, finished or not, stays here so a reloaded page can find it and
show its results, until it is stopped or a new job replaces it.

Anything held here provides: job_id, kind, status, is_active, summary(),
snapshot() and shutdown().
"""

from __future__ import annotations

import threading
from datetime import datetime
from typing import Any

KIND_LABELS = {
    "pretrain": "pre-training",
    "finetune": "supervised fine-tuning",
    "rl": "reinforcement learning",
}


class ActiveJobConflict(Exception):
    """Raised when a job is asked to start while another is active."""

    def __init__(self, active: Any) -> None:
        self.summary = active.summary()
        super().__init__(describe_conflict(self.summary))

    def detail(self) -> dict[str, Any]:
        return {"message": str(self), "active_job": self.summary}


def describe_conflict(summary: dict[str, Any]) -> str:
    kind = KIND_LABELS.get(summary.get("kind", ""), summary.get("kind", "training"))
    step = int(summary.get("iter") or 0)
    max_iters = summary.get("max_iters")
    progress = f"step {step:,} of {int(max_iters):,}" if max_iters else f"step {step:,}"
    started = datetime.fromtimestamp(summary.get("created_at", 0)).strftime(
        "%H:%M on %d %b"
    )
    return (
        f"A {kind} job is already {summary.get('status', 'active')} "
        f"({progress}, started {started}, job {summary.get('job_id')}). "
        "Stop it before starting another."
    )


class ActiveJobs:
    def __init__(self) -> None:
        self._current: Any | None = None
        self._lock = threading.Lock()

    def current(self) -> Any | None:
        """The job a page should show: active, or finished and not yet cleared."""
        with self._lock:
            return self._current

    def active(self) -> Any | None:
        """The job that is running or paused, if any."""
        with self._lock:
            job = self._current
        return job if job is not None and job.is_active else None

    def ensure_free(self) -> None:
        """Raise ActiveJobConflict if a job is running or paused."""
        active = self.active()
        if active is not None:
            raise ActiveJobConflict(active)

    def claim(self, job: Any) -> None:
        """Make `job` the current job, or raise ActiveJobConflict.

        A finished job that is still being shown is shut down and replaced.
        """
        with self._lock:
            previous = self._current
            if previous is not None and previous is not job and previous.is_active:
                raise ActiveJobConflict(previous)
            self._current = job
        if previous is not None and previous is not job:
            previous.shutdown()

    def stop(self, job_id: str | None = None) -> dict[str, Any] | None:
        """Stop the current job (if it matches job_id) and free it.

        Returns the job's final summary, or None if there was nothing to stop.
        """
        with self._lock:
            job = self._current
            if job is None or (job_id is not None and job.job_id != job_id):
                return None
            self._current = None
        job.shutdown()
        return job.summary()

    def release(self, job: Any) -> None:
        """Forget `job` if it is current, without stopping it (already stopped)."""
        with self._lock:
            if self._current is job:
                self._current = None
