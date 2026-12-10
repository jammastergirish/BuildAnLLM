"""Reinforcement learning (GRPO) endpoints.

Loading a checkpoint creates an RL job: the model being trained, a frozen copy
of where it started, and an optimiser. It runs like the pre-training and SFT
jobs, on the same machinery (TrainingJob): Start trains round after round in a
background thread until a target number of updates, Pause and Resume work
mid-run, Step applies one update, and every update goes to the page as an
event, so a reloaded page reattaches and rebuilds its charts.

The job counts as the one active job from load until it is stopped, even when
paused or at its target: it holds two copies of a model.
"""

from __future__ import annotations

from collections.abc import Iterator
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pretraining.model.model_loader import load_model_from_checkpoint
from rl.arithmetic import EVAL_SET_SIZE, eval_problems, format_answer, format_prompt
from rl.grpo import GRPOTrainer
from utils import get_device

from backend.app.core.demo import block_if_demo
from backend.app.core.jobs import CurveHistory, TrainingJob
from backend.app.core.state import rl_registry
from backend.app.core.streams import (
    claim_or_409,
    ensure_no_active_job,
    job_event_stream,
    stop_job,
)
from backend.app.schemas.rl import (
    RLCheckRequest,
    RLRoundRequest,
    RLRunRequest,
    RLSessionRequest,
)
from backend.app.services.checkpoints import resolve_checkpoint_path
from backend.app.services.tokenizers import (
    load_tokenizer_for_checkpoint,
    tokenizer_problem,
)

router = APIRouter(prefix="/api/rl", dependencies=[Depends(block_if_demo)])

DEFAULT_TARGET = RLRunRequest.model_fields["target"].default

# The held-out check: each model on unseen problems and on training-pool ones.
CHECK_PARTS: list[tuple[str, bool]] = [
    ("ref", True),
    ("policy", True),
    ("ref", False),
    ("policy", False),
]
# The automatic check, every N updates: the current model on unseen problems.
AUTO_CHECK_PARTS: list[tuple[str, bool]] = [("policy", True)]
AUTO_CHECK_SAMPLES = 4


@dataclass
class RLJob(TrainingJob):
    checkpoint_path: Path | None = None
    checkpoint: dict[str, Any] = field(default_factory=dict)
    # Model details the page shows: tokenizer, parameter count, config.
    session_info: dict[str, Any] = field(default_factory=dict)

    # A round takes a second or more and every update is a point on the
    # page's charts, so send each one.
    PUBLISH_EVERY_STEP = True

    def __post_init__(self) -> None:
        super().__post_init__()
        self.max_iters = DEFAULT_TARGET
        self.round_settings: dict[str, Any] = RLRoundRequest().model_dump()
        self.latest_round: dict[str, Any] | None = None
        self.saved_path: str | None = None
        self.last_check: dict[str, Any] | None = None
        # Where the marker changed: [{"iter": 300, "marker": "gullible"}, ...]
        self.marker_switches: list[dict[str, Any]] = []
        self.check_progress: dict[str, Any] | None = None
        # The frozen starting model never changes, so each setting of the
        # check scores it only once.
        self._ref_results: dict[tuple, dict[str, Any]] = {}

    @property
    def session_id(self) -> str:
        """The registry and the page call the job's id a session id."""
        return self.job_id

    # --------------------------------------------------------------- settings

    def apply(self, request: RLRunRequest) -> None:
        """Take the page's settings for the next rounds."""
        # A new marker takes effect from the next update, on the model as it
        # is: nothing is reloaded, so you can train honestly and then switch.
        marker = request.round.marker
        if marker != self.round_settings.get("marker", "strict"):
            switch = {"iter": self.step, "marker": marker}
            self.marker_switches.append(switch)
            self._emit("marker", switch)
        self.round_settings = request.round.model_dump()
        self.eval_interval = request.auto_check_every
        self.max_iters = request.target
        self.settings.update(
            round=self.round_settings,
            target=request.target,
            auto_check_every=request.auto_check_every,
        )

    def _round_kwargs(self) -> dict[str, Any]:
        r = self.round_settings
        return {
            "digits": r["digits"],
            "group": r["group"],
            "problems": r["problems"],
            "max_new": r["max_new_tokens"],
            "temperature": r["temperature"],
            "beta": r["beta"],
            "marker": r.get("marker", "strict"),
        }

    # ------------------------------------------------- one update, as a step

    def _train_step(self) -> dict[str, Any]:
        result = self.trainer.run_round(train=True, **self._round_kwargs())
        self.latest_round = result
        return {**result["update"], "round": result}

    def _metrics_payload(
        self, metrics: dict[str, Any], include_batch: bool
    ) -> dict[str, Any]:
        r = metrics["round"]
        return {
            "loss": metrics["loss"],
            "grad_norm": metrics["grad_norm"],
            "kl": metrics["kl"],
            "mean_reward": r["mean_reward"],
            "format_rate": r["format_rate"],
            "marks_rate": r["marks_rate"],
            "correct_rate": r["correct_rate"],
            "digits_per_answer": r["digits_per_answer"],
            "marker": r["marker"],
            # Every answer of the round, for the Latest Round panel.
            "round": r,
        }

    def _history_point(self, payload: dict[str, Any]) -> dict[str, Any]:
        keys = (
            "iter",
            "mean_reward",
            "format_rate",
            "marks_rate",
            "correct_rate",
            "digits_per_answer",
            "kl",
            "marker",
        )
        return {k: payload.get(k) for k in keys}

    def _run_eval(self) -> None:
        """The automatic held-out check, every `auto_check_every` updates."""
        r = self.round_settings
        settings = {
            "digits": r["digits"],
            "samples": AUTO_CHECK_SAMPLES,
            "temperature": r["temperature"],
            "max_new_tokens": r["max_new_tokens"],
            "marker": r.get("marker", "strict"),
        }
        with self.lock:
            if self.trainer is None:
                return
            (result,) = self.check(AUTO_CHECK_PARTS, settings, "automatic check")
        self._emit(
            "eval",
            {
                "iter": self.step,
                "correct_rate": result["correct_rate"],
                "format_rate": result["format_rate"],
                "marks_rate": result["marks_rate"],
                "marker": settings["marker"],
                "digits": settings["digits"],
                "n_problems": result["n_problems"],
            },
        )

    def _finish(self) -> None:
        """At the target, pause rather than finish: the model stays loaded for
        more training, a check, or a save."""
        self._run_event.clear()
        if self.status == "running":
            self.status = "paused"
        self._freeze_time()
        self._flush_progress()
        self._emit("status", self._status_payload())

    # ---------------------------------------------------------------- running

    def run_to(self, target: int) -> None:
        """Train until `target` updates have been applied."""
        if self.step >= target:
            raise HTTPException(
                status_code=400,
                detail=f"{self.step} updates are already applied. Set a higher target to train further.",
            )
        if self.thread_alive:
            self.resume()
        else:
            self.start()

    @contextmanager
    def exclusive(self) -> Iterator[GRPOTrainer]:
        """Hold the model for a request: a check, a sample, a reset or a save.

        If training is running, it waits for the current round to finish,
        then carries on afterwards.
        """
        carry_on = self._run_event.is_set() and self.status == "running"
        self._run_event.clear()
        try:
            with self.lock:
                if self.trainer is None:
                    raise HTTPException(status_code=404, detail="Session was stopped")
                yield self.trainer
        finally:
            if carry_on and self.status == "running":
                self._run_event.set()

    # ------------------------------------------------------- held-out check

    def check(
        self, parts: list[tuple[str, bool]], settings: dict[str, Any], label: str
    ) -> list[dict[str, Any]]:
        """Score each (model, held_out) part. The caller holds self.lock.

        Sends "check_progress" events as answers are scored, the way training
        sends its steps, so the page's bar is real.
        """
        key = (
            settings["digits"],
            settings["samples"],
            settings["temperature"],
            settings["max_new_tokens"],
            settings.get("marker", "strict"),
        )
        todo = [
            p
            for p in parts
            if not (p[0] == "ref" and key + (p[1],) in self._ref_results)
        ]
        total = sum(
            len(eval_problems(settings["digits"], held_out)) for _, held_out in todo
        )
        total *= settings["samples"]
        done = 0
        self._report_check(done, total, label)

        def tick(n: int) -> None:
            nonlocal done
            done += n
            self._report_check(done, total, label)

        results = []
        try:
            for which, held_out in parts:
                cached = (
                    self._ref_results.get(key + (held_out,)) if which == "ref" else None
                )
                if cached is not None:
                    results.append(cached)
                    continue
                result = self.trainer.evaluate(
                    digits=settings["digits"],
                    samples=settings["samples"],
                    temperature=settings["temperature"],
                    max_new=settings["max_new_tokens"],
                    which=which,
                    held_out=held_out,
                    on_progress=tick,
                    marker=settings.get("marker", "strict"),
                )
                result.pop(
                    "problems", None
                )  # every problem's answers: too much to send
                if which == "ref":
                    self._ref_results[key + (held_out,)] = result
                results.append(result)
        finally:
            self.check_progress = None
            self._emit(
                "check_progress",
                {"done": done, "total": total, "label": label, "finished": True},
            )
        return results

    def _report_check(self, done: int, total: int, label: str) -> None:
        self.check_progress = {"done": done, "total": total, "label": label}
        self._emit("check_progress", {**self.check_progress, "finished": False})

    # ---------------------------------------------------------------- status

    def summary(self) -> dict[str, Any]:
        payload = super().summary()
        payload["final_checkpoint"] = self.saved_path
        return payload

    def _snapshot_locked(self) -> dict[str, Any]:
        return {
            **super()._snapshot_locked(),
            "session": self.session_info,
            "latest_round": self.latest_round,
            "check": self.last_check,
            "check_progress": self.check_progress,
            "saved_path": self.saved_path,
            "marker_switches": list(self.marker_switches),
        }

    def clear_history(self) -> None:
        """After a reset: the charts start again from update 0."""
        with self._history_lock:
            self._curve = CurveHistory()
            self._last_metrics_payload = None
            self._evals = []
        self.step = 0
        self.latest_round = None
        self.last_check = None
        # Back to the start: the marker in force now is where the chart begins.
        self.marker_switches = []
        self.accumulated_time = 0.0
        if self.started_at is not None:
            self.started_at = time.time()


def _get(session_id: str) -> RLJob:
    job = rl_registry.get(session_id)
    if not job:
        raise HTTPException(status_code=404, detail="Session not found")
    return job


@router.post("/sessions")
def create_session(request: RLSessionRequest) -> dict:
    try:
        checkpoint_path = resolve_checkpoint_path(request.checkpoint_id)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    ensure_no_active_job()
    device = get_device()
    model, cfg, checkpoint = load_model_from_checkpoint(str(checkpoint_path), device)

    tokenizer_type = checkpoint.get("tokenizer_type", "character")
    try:
        tokenizer = load_tokenizer_for_checkpoint(
            checkpoint_path, tokenizer_type, cfg.d_vocab
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    problem = tokenizer_problem(tokenizer)
    if problem:
        raise HTTPException(status_code=400, detail=problem)

    trainer = GRPOTrainer(
        model,
        tokenizer,
        device,
        tokenizer_type,
        lr=request.learning_rate,
        beta=request.beta,
    )
    session_id = uuid4().hex
    job = RLJob(
        job_id=session_id,
        kind="rl",
        trainer=trainer,
        eval_interval=0,
        save_interval=0,
        checkpoint_path=checkpoint_path,
        checkpoint=checkpoint,
        session_info={
            "session_id": session_id,
            "tokenizer_type": tokenizer_type,
            "param_count_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
            "cfg": cfg.to_dict(),
            "is_finetuned": bool(checkpoint.get("is_finetuned", False)),
            "example_prompt": format_prompt(42, 35),
            "example_answer": format_answer(77),
            "eval_set_size": EVAL_SET_SIZE,
        },
    )
    job.settings = {"load": request.model_dump()}
    job.on_shutdown.append(lambda: rl_registry.remove(session_id))
    del model, trainer
    claim_or_409(job)  # paused, with no thread yet, until Start or Step
    rl_registry.add(job)
    return job.session_info


@router.delete("/sessions/{session_id}")
def delete_session(session_id: str) -> dict:
    stop_job(_get(session_id))
    return {"status": "deleted"}


@router.get("/sessions/{session_id}/snapshot")
def snapshot(session_id: str) -> dict:
    return _get(session_id).snapshot()


@router.get("/sessions/{session_id}/events")
def stream_events(session_id: str) -> StreamingResponse:
    return StreamingResponse(
        job_event_stream(_get(session_id)), media_type="text/event-stream"
    )


@router.post("/sessions/{session_id}/run")
def run(session_id: str, request: RLRunRequest) -> dict:
    """Start or resume: train until `target` updates have been applied."""
    job = _get(session_id)
    if job.trainer is None:
        raise HTTPException(status_code=404, detail="Session was stopped")
    job.apply(request)
    job.run_to(request.target)
    return job.summary()


@router.post("/sessions/{session_id}/pause")
def pause(session_id: str) -> dict:
    job = _get(session_id)
    job.pause()
    return job.summary()


@router.post("/sessions/{session_id}/step")
def step(session_id: str, request: RLRunRequest) -> dict:
    """Apply exactly one update."""
    job = _get(session_id)
    if job.trainer is None:
        raise HTTPException(status_code=404, detail="Session was stopped")
    if job.status == "running":
        raise HTTPException(
            status_code=409, detail="Training is running. Pause it before stepping."
        )
    job.apply(request)
    try:
        return {"metrics": job.step_once()}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/sessions/{session_id}/sample")
def sample(session_id: str, request: RLRoundRequest) -> dict:
    """Ask and score one round without changing the weights."""
    job = _get(session_id)
    problem = (
        (request.a, request.b)
        if request.a is not None and request.b is not None
        else None
    )
    with job.exclusive() as trainer:
        result = trainer.run_round(
            train=False,
            digits=request.digits,
            group=request.group,
            max_new=request.max_new_tokens,
            temperature=request.temperature,
            problems=request.problems,
            beta=request.beta,
            problem=problem,
            marker=request.marker,
        )
        job.latest_round = result
    return result


@router.post("/sessions/{session_id}/check")
def held_out_check(session_id: str, request: RLCheckRequest) -> dict:
    """Score both models on unseen and training-pool problems.

    Progress goes out on the job's event stream as answers are scored.
    """
    job = _get(session_id)
    settings = request.model_dump()
    with job.exclusive():
        results = job.check(CHECK_PARTS, settings, "held-out check")
        job.last_check = {
            # How many updates the current model had when it was measured.
            "step": job.step,
            "settings": settings,
            "eval_set_size": EVAL_SET_SIZE,
            "results": results,
        }
    return job.last_check


@router.post("/sessions/{session_id}/reset")
def reset(session_id: str) -> dict:
    """Throw away every update: copy the starting weights back."""
    job = _get(session_id)
    with job.exclusive() as trainer:
        trainer.reset()
        job.clear_history()
    job._emit("status", job._status_payload())
    return {"step": job.step}


@router.post("/sessions/{session_id}/save")
def save(session_id: str) -> dict:
    job = _get(session_id)
    run_dir = job.checkpoint_path.parent
    if run_dir.name in {"sft", "rl"}:
        run_dir = run_dir.parent
    with job.exclusive() as trainer:
        path = trainer.save_checkpoint(str(run_dir / "rl"), job.checkpoint)
        job.saved_path = path
    return {"path": path, "step": job.step}
