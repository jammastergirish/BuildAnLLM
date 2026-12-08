"""Unit tests for job and registry helpers."""

import time

import pytest

from backend.app.core.jobs import InferenceRegistry, JobRegistry, TrainingJob


class DummyTrainer:
    def __init__(self, max_iters: int = 2) -> None:
        self.max_iters = max_iters
        self.calls = 0
        self.saved = []
        self.saved_graph = False

    def train_single_step(self):
        self.calls += 1
        return {
            "loss": 1.0,
            "running_loss": 1.0,
            "grad_norm": 0.1,
        }

    def save_checkpoint(self, step: int, is_final: bool = False):
        self.saved.append((step, is_final))

    def save_loss_graph(self):
        self.saved_graph = True


@pytest.mark.unit
class TestTrainingJob:
    def test_step_once_completes_and_saves(self):
        trainer = DummyTrainer(max_iters=2)
        job = TrainingJob(
            job_id="job-1",
            kind="pretrain",
            trainer=trainer,
            eval_interval=0,
            save_interval=0,
        )

        payload = job.step_once()
        assert payload["iter"] == 1
        assert job.status == "paused"

        payload = job.step_once()
        assert payload["iter"] == 2
        assert job.status == "completed"
        assert trainer.saved[-1] == (2, True)
        assert trainer.saved_graph is True

    def test_pause_and_resume_update_status(self):
        trainer = DummyTrainer(max_iters=1)
        job = TrainingJob(
            job_id="job-2",
            kind="pretrain",
            trainer=trainer,
            eval_interval=0,
            save_interval=0,
        )
        job.status = "running"
        job.started_at = time.time()
        job.pause()
        assert job.status == "paused"
        job.resume()
        assert job.status == "running"


@pytest.mark.unit
def test_job_registry_crud():
    registry = JobRegistry()
    trainer = DummyTrainer()
    job = TrainingJob(
        job_id="job-3",
        kind="pretrain",
        trainer=trainer,
        eval_interval=0,
        save_interval=0,
    )
    registry.add(job)
    assert registry.get("job-3") is job
    registry.remove("job-3")
    assert registry.get("job-3") is None


@pytest.mark.unit
def test_inference_registry_crud():
    registry = InferenceRegistry()
    class DummySession:
        def __init__(self, session_id: str) -> None:
            self.session_id = session_id

    session = DummySession("session-1")
    registry.add(session)
    assert registry.get("session-1") is session
    registry.remove("session-1")
    assert registry.list() == {}


@pytest.mark.unit
def test_curve_history_thins_long_runs():
    """A 30,000-step run keeps at most MAX_CURVE_POINTS evenly spaced points."""
    from backend.app.core.jobs import MAX_CURVE_POINTS, CurveHistory

    curve = CurveHistory()
    for step in range(1, 30001):
        curve.add(step, {"iter": step})
    iters = [p["iter"] for p in curve.points]
    assert len(iters) < MAX_CURVE_POINTS
    assert iters == sorted(iters)
    assert iters[0] == 1  # the untrained loss is kept
    assert iters[-1] > 29_000
    gaps = {b - a for a, b in zip(iters[1:], iters[2:])}
    assert len(gaps) == 1  # evenly spaced after the first point


@pytest.mark.unit
def test_event_hub_sends_to_every_page_and_keeps_nothing_unread():
    from backend.app.core.jobs import EventHub

    hub = EventHub()
    hub.put("log", {"n": 0})  # nobody listening: dropped, not stored
    first, second = hub.subscribe(), hub.subscribe()
    hub.put("log", {"n": 1})
    assert EventHub.get(first).data == {"n": 1}
    assert EventHub.get(second).data == {"n": 1}
    assert EventHub.get(first, timeout=0.01) is None
    hub.unsubscribe(second)
    hub.put("log", {"n": 2})
    assert EventHub.get(second, timeout=0.01) is None
