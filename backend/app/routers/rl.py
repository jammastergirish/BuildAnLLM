"""Reinforcement learning (GRPO) endpoints.

A session holds one model being trained, a frozen copy of where it started, and
an optimiser. The page drives it one round at a time: each round samples a
group of answers per problem, scores them, and (when training) applies one
update. Nothing runs in the background, so the page can show every round.

A loaded session counts as the active training job: it holds two copies of a
model, so no other job may start until it is stopped. It keeps its history so
a reloaded page can show every update so far.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from pretraining.model.model_loader import load_model_from_checkpoint
from rl.arithmetic import format_answer, format_prompt
from rl.grpo import GRPOTrainer
from utils import get_device

from backend.app.core import state
from backend.app.core.active import ActiveJobConflict
from backend.app.core.demo import block_if_demo
from backend.app.core.jobs import free_device_memory
from backend.app.core.state import rl_registry
from backend.app.schemas.rl import RLEvalRequest, RLRoundRequest, RLSessionRequest
from backend.app.services.checkpoints import resolve_checkpoint_path
from backend.app.services.tokenizers import load_tokenizer_for_checkpoint

router = APIRouter(prefix="/api/rl", dependencies=[Depends(block_if_demo)])


class RLSession:
    kind = "rl"

    def __init__(
        self,
        session_id: str,
        trainer: GRPOTrainer,
        checkpoint_path: Path,
        checkpoint: dict,
    ):
        self.session_id = session_id
        self.trainer = trainer
        self.checkpoint_path = checkpoint_path
        self.checkpoint = checkpoint
        self.created_at = time.time()
        self.status = "paused"  # "running" while a round or check is in progress
        # What the page needs to rebuild itself after a reload.
        self.settings: Dict[str, Any] = {}
        self.session_info: Dict[str, Any] = {}
        self.updates: List[Dict[str, Any]] = []
        self.latest_round: Optional[Dict[str, Any]] = None
        self.evals: List[Dict[str, Any]] = []
        self.saved_path: Optional[str] = None
        self._busy = 0
        self._busy_lock = threading.Lock()

    @property
    def job_id(self) -> str:
        return self.session_id

    @property
    def is_active(self) -> bool:
        return self.trainer is not None

    def busy(self):
        """Mark the session as running for the length of a `with` block."""
        session = self

        class _Busy:
            def __enter__(self_inner):
                with session._busy_lock:
                    session._busy += 1
                    session.status = "running"

            def __exit__(self_inner, *exc):
                with session._busy_lock:
                    session._busy -= 1
                    if session._busy == 0 and session.trainer is not None:
                        session.status = "paused"

        return _Busy()

    def summary(self) -> Dict[str, Any]:
        return {
            "job_id": self.session_id,
            "kind": self.kind,
            "status": self.status,
            "iter": self.trainer.step if self.trainer is not None else len(self.updates),
            "max_iters": None,
            "created_at": self.created_at,
            "elapsed_time": time.time() - self.created_at,
            "error": None,
            "output_dir": None,
            "final_checkpoint": self.saved_path,
        }

    def snapshot(self) -> Dict[str, Any]:
        return {
            "job": self.summary(),
            "settings": self.settings,
            "session": self.session_info,
            "updates": list(self.updates),
            "latest_round": self.latest_round,
            "evals": list(self.evals),
            "saved_path": self.saved_path,
        }

    def record_round(self, request: RLRoundRequest, result: Dict[str, Any]) -> None:
        self.settings["round"] = request.model_dump()
        self.latest_round = result
        if result.get("trained") and result.get("update"):
            self.updates.append({
                "step": result["step"],
                "mean_reward": result["mean_reward"],
                "format_rate": result["format_rate"],
                "correct_rate": result["correct_rate"],
                "kl": result["update"]["kl"],
            })

    def shutdown(self) -> None:
        """Drop the model, its frozen copy and the optimiser, and free their memory."""
        trainer = self.trainer
        if trainer is None:
            return
        with trainer.lock:  # let a round in progress finish
            self.trainer = None
            self.status = "canceled"
        rl_registry.remove(self.session_id)
        del trainer
        free_device_memory()


def tokenizer_problem(tokenizer) -> str | None:
    """Why this tokenizer cannot do the task, or None if it can.

    The task needs digits, '+', '?', a newline and the <answer> tags. A
    tokenizer trained only on a novel may have no tokens for some of these,
    and then the prompt and the tags come back garbled.
    """
    sample = format_prompt(42, 35) + format_answer(77)
    try:
        decoded = tokenizer.decode(tokenizer.encode(sample))
    except Exception as exc:  # e.g. a character tokenizer missing '<'
        return f"The tokenizer cannot encode the arithmetic prompt ({exc})."
    if decoded != sample:
        return (
            "This checkpoint's tokenizer cannot represent the arithmetic prompt: "
            f"{sample!r} comes back as {decoded!r}. Use a checkpoint trained with "
            "the GPT-2 (tiktoken) tokenizer."
        )
    return None


def _get(session_id: str) -> RLSession:
    session = rl_registry.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


def _trainer(session: RLSession) -> GRPOTrainer:
    trainer = session.trainer
    if trainer is None:
        raise HTTPException(status_code=404, detail="Session was stopped")
    return trainer


def _ensure_free() -> None:
    try:
        state.active_jobs.ensure_free()
    except ActiveJobConflict as exc:
        raise HTTPException(status_code=409, detail=exc.detail()) from exc


@router.post("/sessions")
def create_session(request: RLSessionRequest) -> dict:
    try:
        checkpoint_path = resolve_checkpoint_path(request.checkpoint_id)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    _ensure_free()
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
    session = RLSession(session_id, trainer, checkpoint_path, checkpoint)
    session.settings = {"load": request.model_dump()}
    session.session_info = {
        "session_id": session_id,
        "tokenizer_type": tokenizer_type,
        "param_count_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "cfg": cfg.to_dict(),
        "is_finetuned": bool(checkpoint.get("is_finetuned", False)),
        "example_prompt": format_prompt(42, 35),
        "example_answer": format_answer(77),
    }
    try:
        state.active_jobs.claim(session)
    except ActiveJobConflict as exc:
        del session, trainer, model
        free_device_memory()
        raise HTTPException(status_code=409, detail=exc.detail()) from exc
    rl_registry.add(session)
    return session.session_info


@router.delete("/sessions/{session_id}")
def delete_session(session_id: str) -> dict:
    session = _get(session_id)
    if state.active_jobs.stop(session_id) is None:
        session.shutdown()
    return {"status": "deleted"}


@router.get("/sessions/{session_id}/snapshot")
def snapshot(session_id: str) -> dict:
    return _get(session_id).snapshot()


@router.post("/sessions/{session_id}/round")
def run_round(session_id: str, request: RLRoundRequest) -> dict:
    session = _get(session_id)
    problem = None
    if request.a is not None and request.b is not None:
        problem = (request.a, request.b)
    try:
        with session.busy():
            result = _trainer(session).run_round(
                train=request.train,
                digits=request.digits,
                group=request.group,
                max_new=request.max_new_tokens,
                temperature=request.temperature,
                problems=request.problems,
                beta=request.beta,
                problem=problem,
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    session.record_round(request, result)
    return result


@router.post("/sessions/{session_id}/evaluate")
def evaluate(session_id: str, request: RLEvalRequest) -> dict:
    session = _get(session_id)
    with session.busy():
        result = _trainer(session).evaluate(
            digits=request.digits,
            samples=request.samples,
            temperature=request.temperature,
            max_new=request.max_new_tokens,
            which=request.which,
            held_out=request.held_out,
        )
    # Keep the settings it was measured under: a reloaded page only shows
    # results that match its current settings.
    session.evals.append({**result, "settings": request.model_dump()})
    return result


@router.post("/sessions/{session_id}/reset")
def reset(session_id: str) -> dict:
    session = _get(session_id)
    trainer = _trainer(session)
    with trainer.lock:
        trainer.reset()
    session.updates = []
    session.latest_round = None
    session.evals = [e for e in session.evals if e.get("which") == "ref"]
    return {"step": trainer.step}


@router.post("/sessions/{session_id}/save")
def save(session_id: str) -> dict:
    session = _get(session_id)
    run_dir = session.checkpoint_path.parent
    if run_dir.name in {"sft", "rl"}:
        run_dir = run_dir.parent
    trainer = _trainer(session)
    with trainer.lock:
        path = trainer.save_checkpoint(str(run_dir / "rl"), session.checkpoint)
    session.saved_path = path
    return {"path": path, "step": trainer.step}
