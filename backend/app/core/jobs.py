"""Background job management for training workflows."""

from __future__ import annotations

import gc
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from queue import Empty, Full, Queue
from typing import Any

from backend.app.services.samples import SampleExtras, generate_sample

# A job is "active" while it can still train: it holds the machine and blocks
# a second job from starting. Finished jobs stay viewable but are not active.
ACTIVE_STATUSES = {"running", "paused"}
FINISHED_STATUSES = {"completed", "error", "canceled"}

# The loss curve kept for a page that reattaches. Past this many points every
# other point is dropped and only every 2nd, 4th, ... step is kept after that,
# so a 30,000-step run sends at most this many points instead of 30,000.
MAX_CURVE_POINTS = 2000
MAX_LOG_LINES = 300
# Live loss and log updates go to the page at most this often. History still
# records every step; this only spares the browser a re-render per step.
PUBLISH_INTERVAL_S = 0.2


@dataclass
class JobEvent:
    event: str
    data: dict[str, Any]


class EventHub:
    """Sends each event to every connected page.

    Each event stream subscribes and gets its own queue. With nobody
    connected, events are dropped rather than piling up: the job's history,
    not the queue, is what a page reads when it (re)attaches.
    """

    QUEUE_SIZE = 2000

    def __init__(self) -> None:
        self._subscribers: list[Queue[JobEvent]] = []
        self._lock = threading.Lock()

    def put(self, event: str, data: dict[str, Any]) -> None:
        with self._lock:
            subscribers = list(self._subscribers)
        for queue in subscribers:
            try:
                queue.put_nowait(JobEvent(event=event, data=data))
            except Full:  # a stalled page; it catches up from history on reconnect
                pass

    def subscribe(self) -> Queue[JobEvent]:
        queue: Queue[JobEvent] = Queue(maxsize=self.QUEUE_SIZE)
        with self._lock:
            self._subscribers.append(queue)
        return queue

    def unsubscribe(self, queue: Queue[JobEvent]) -> None:
        with self._lock:
            if queue in self._subscribers:
                self._subscribers.remove(queue)

    @staticmethod
    def get(queue: Queue[JobEvent], timeout: float = 1.0) -> JobEvent | None:
        try:
            return queue.get(timeout=timeout)
        except Empty:
            return None


class CurveHistory:
    """Loss-curve points, thinned so the list never passes MAX_CURVE_POINTS.

    Keeps the first step (the untrained loss) and every step that is a
    multiple of `stride`. When the list fills up, the stride doubles and the
    points in between are dropped, so the curve stays evenly spaced.
    """

    def __init__(self, max_points: int = MAX_CURVE_POINTS) -> None:
        self.max_points = max_points
        self.stride = 1
        self.points: list[dict[str, Any]] = []

    def add(self, step: int, point: dict[str, Any]) -> None:
        if self.points and step % self.stride != 0:
            return
        self.points.append(point)
        if len(self.points) >= self.max_points:
            self.stride *= 2
            first, rest = self.points[0], self.points[1:]
            self.points = [first] + [p for p in rest if p["iter"] % self.stride == 0]


def free_device_memory() -> None:
    """Return freed tensors' memory to the GPU, so a stopped job's model is really gone."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:  # pragma: no cover - best effort
        pass


@dataclass
class SampleSettings:
    """What to write, and how often, while a pre-training or fine-tuning job runs."""

    prompt: str
    interval: int
    max_new_tokens: int
    # End each sample once it writes this, e.g. "</answer>".
    stop: str | None = None
    # Adds details to each sample, e.g. whether an arithmetic answer is right.
    extras: SampleExtras | None = None


@dataclass
class TrainingJob:
    """State for a training job: pre-training, SFT, or RL (see RLJob).

    A subclass changes what one step does, what it reports and what happens
    at the end by overriding _train_step, _metrics_payload, _history_point,
    _run_eval and _finish. Everything else (the thread, pause and resume, the
    event stream and the history a reloaded page reads) is shared.
    """

    # Send every step's metrics to the page instead of at most one every
    # PUBLISH_INTERVAL_S. For slow steps whose every point matters.
    PUBLISH_EVERY_STEP = False

    job_id: str
    kind: str
    trainer: Any
    eval_interval: int
    save_interval: int
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    accumulated_time: float = 0.0
    status: str = "paused"
    step: int = 0
    error: str | None = None
    events: EventHub = field(default_factory=EventHub)
    lock: threading.Lock = field(default_factory=threading.Lock)
    _run_event: threading.Event = field(default_factory=threading.Event)
    _stop_event: threading.Event = field(default_factory=threading.Event)
    _thread: threading.Thread | None = None
    last_metrics: dict[str, Any] | None = None
    sample_settings: SampleSettings | None = None
    # The request that started the job, so a reattaching page can show what is
    # actually training. Set by the router.
    settings: dict[str, Any] = field(default_factory=dict)
    # Where checkpoints go, for the "saved to" note once the job finishes.
    output_dir: str | None = None
    # Called once when the job is shut down, e.g. to drop it from a registry.
    on_shutdown: list[Callable[[], None]] = field(default_factory=list)
    max_iters: int = 0

    def __post_init__(self) -> None:
        self.max_iters = int(getattr(self.trainer, "max_iters", 0) or 0)
        self._history_lock = threading.Lock()
        self._curve = CurveHistory()
        self._last_metrics_payload: dict[str, Any] | None = None
        self._evals: list[dict[str, Any]] = []
        self._samples: list[dict[str, Any]] = []
        self._logs: deque[str] = deque(maxlen=MAX_LOG_LINES)
        self._checkpoints: list[int] = []
        self._last_publish = 0.0
        self._pending_progress: tuple[dict[str, Any], str] | None = None
        self._shut_down = False

    # ------------------------------------------------------------- lifecycle

    def start(self, paused: bool = False) -> None:
        if self._thread and self._thread.is_alive():
            return
        if paused:
            self._run_event.clear()
            self.status = "paused"
        else:
            self._run_event.set()
            self.status = "running"
            if self.started_at is None:
                self.started_at = time.time()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        self._emit("status", self._status_payload())

    def pause(self) -> None:
        self._run_event.clear()
        if self.status not in FINISHED_STATUSES:
            self.status = "paused"
        self._freeze_time()
        self._flush_progress()
        self._emit("status", self._status_payload())

    def resume(self) -> None:
        if self.status in FINISHED_STATUSES:
            return
        self._run_event.set()
        self.status = "running"
        if self.started_at is None:
            self.started_at = time.time()
        self._emit("status", self._status_payload())

    def cancel(self) -> None:
        self._stop_event.set()
        self._run_event.set()
        if self.status not in {"completed", "error"}:
            self.status = "canceled"
        self._freeze_time()
        self._emit("status", self._status_payload())

    def shutdown(self, timeout: float = 120.0) -> None:
        """Stop training for good and free the model.

        Ends the training thread (waiting for the current step to finish),
        then drops the trainer, which holds the model, optimiser and data, and
        returns the memory to the GPU. Safe to call more than once.
        """
        if self._shut_down:
            return
        self.cancel()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)
        with self.lock:  # no step or sample is mid-flight
            self._shut_down = True
            self.trainer = None
        for callback in self.on_shutdown:
            try:
                callback()
            except Exception:  # pragma: no cover - best effort
                pass
        free_device_memory()

    @property
    def is_active(self) -> bool:
        return self.status in ACTIVE_STATUSES

    @property
    def thread_alive(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    # -------------------------------------------------------------- training

    def step_once(self, include_batch: bool = False) -> dict[str, Any]:
        with self.lock:
            step_start = time.time()
            metrics = self._train_step()
            self.step += 1
            self.last_metrics = metrics
            if self.started_at is None:
                self.accumulated_time += time.time() - step_start
            payload = self._metrics_payload(metrics, include_batch=include_batch)
            payload["iter"] = self.step
            payload["max_iters"] = self.max_iters
            payload.update(self._timing_payload())
            log_line = _format_log_line(
                self.kind, self.step, self.max_iters, metrics, payload
            )
            print(log_line, flush=True)
            # A manual step is always shown straight away.
            self._progress(payload, log_line, force=True)
            self._maybe_sample()
            if self.step >= self.max_iters and self.status != "canceled":
                self._finish()
            return payload

    def _run_loop(self) -> None:
        try:
            if self.sample_settings is not None and self.step == 0:
                # A baseline before any training: what the model writes
                # when it knows nothing.
                with self.lock:
                    sample = self._generate_sample()
                self._emit("sample", sample)
            while not self._stop_event.is_set() and self.step < self.max_iters:
                if not self._run_event.is_set():
                    time.sleep(0.1)
                    continue
                with self.lock:
                    metrics = self._train_step()
                    self.step += 1
                    self.last_metrics = metrics
                    payload = self._metrics_payload(metrics, include_batch=False)
                    payload["iter"] = self.step
                    payload["max_iters"] = self.max_iters
                    payload.update(self._timing_payload())
                    sample = self._generate_sample() if self._sample_due() else None
                log_line = _format_log_line(
                    self.kind, self.step, self.max_iters, metrics, payload
                )
                print(log_line, flush=True)
                notable = (
                    self.PUBLISH_EVERY_STEP
                    or sample is not None
                    or self._eval_due()
                    or self._save_due()
                )
                self._progress(
                    payload, log_line, force=notable or self.step >= self.max_iters
                )
                if sample is not None:
                    self._emit("sample", sample)

                if self._eval_due():
                    self._run_eval()

                if self._save_due():
                    self.trainer.save_checkpoint(self.step)
                    self._emit("checkpoint", {"iter": self.step})

            if self.step >= self.max_iters and self.status != "canceled":
                with self.lock:
                    self._finish()
        except Exception as exc:  # pragma: no cover - defensive logging
            self.error = str(exc)
            self.status = "error"
            self._freeze_time()
            self._emit("error", {"message": self.error})

    # ------------------------------------------------- what a subclass changes

    def _train_step(self) -> dict[str, Any]:
        """One training step. The caller holds self.lock."""
        return self.trainer.train_single_step()

    def _metrics_payload(self, metrics: dict[str, Any], include_batch: bool) -> dict[str, Any]:
        """What the page gets for one step (iter and timing are added after)."""
        return _serialize_metrics(metrics, include_batch=include_batch)

    def _history_point(self, payload: dict[str, Any]) -> dict[str, Any]:
        """The part of a step's payload kept for a page that reattaches."""
        return _curve_point(payload)

    def _run_eval(self) -> None:
        """Every eval_interval steps: measure the model and emit an "eval" event."""
        losses = self.trainer.estimate_loss()
        self._emit(
            "eval",
            {
                "iter": self.step,
                "train_loss": losses.get("train"),
                "val_loss": losses.get("val"),
            },
        )

    def _finish(self) -> None:
        """Save the final checkpoint and mark the job complete. Hold self.lock."""
        self.trainer.save_checkpoint(self.max_iters, is_final=True)
        if hasattr(self.trainer, "save_loss_graph"):
            self.trainer.save_loss_graph()
        self.status = "completed"
        self._freeze_time()
        self._flush_progress()
        self._emit("done", self._status_payload())

    def _eval_due(self) -> bool:
        return self.eval_interval > 0 and self.step % self.eval_interval == 0

    def _save_due(self) -> bool:
        return self.save_interval > 0 and self.step % self.save_interval == 0

    # --------------------------------------------------------------- samples

    def sample_now(self) -> dict[str, Any]:
        """Write a sample on demand, including while the job is paused."""
        with self.lock:
            sample = self._generate_sample(on_demand=True)
        self._emit("sample", sample)
        return sample

    def _sample_due(self) -> bool:
        settings = self.sample_settings
        return (
            settings is not None
            and settings.interval > 0
            and self.step % settings.interval == 0
        )

    def _maybe_sample(self) -> None:
        """Called with the lock held, after a step."""
        if self._sample_due():
            self._emit("sample", self._generate_sample())

    def _generate_sample(self, on_demand: bool = False) -> dict[str, Any]:
        """Generate from the live model. The caller must hold self.lock."""
        settings = self.sample_settings
        if settings is None:
            raise ValueError("This job was not set up to write samples")
        model, tokenizer, device = self.trainer.model, self.trainer.tokenizer, self.trainer.device
        result = generate_sample(
            model, tokenizer, device, settings.prompt, settings.max_new_tokens, stop=settings.stop
        )
        if settings.extras is not None and not result.get("error"):
            result.update(settings.extras(model, tokenizer, device, result))
        return {
            "iter": self.step,
            "elapsed_time": self._elapsed_time(),
            "on_demand": on_demand,
            **result,
        }

    # ----------------------------------------------------- events and history

    def _emit(self, event: str, data: dict[str, Any]) -> None:
        """Record an event in the job's history and send it to every page."""
        with self._history_lock:
            self._record(event, data)
            self.events.put(event, data)

    def _record(self, event: str, data: dict[str, Any]) -> None:
        if event == "eval":
            self._evals.append(data)
        elif event == "sample":
            self._samples.append(data)
        elif event == "checkpoint":
            self._checkpoints.append(data.get("iter", self.step))

    def _progress(
        self, payload: dict[str, Any], log_line: str, force: bool = False
    ) -> None:
        """Record one step's metrics; send them to pages at most every PUBLISH_INTERVAL_S."""
        with self._history_lock:
            self._curve.add(payload["iter"], self._history_point(payload))
            self._last_metrics_payload = payload
            self._logs.append(log_line)
            now = time.time()
            if force or now - self._last_publish >= PUBLISH_INTERVAL_S:
                self._last_publish = now
                self._pending_progress = None
                self.events.put("log", {"message": log_line, "iter": payload["iter"]})
                self.events.put("metrics", payload)
            else:
                self._pending_progress = (payload, log_line)

    def _flush_progress(self) -> None:
        """Send the newest metrics if they were held back, e.g. on pause."""
        with self._history_lock:
            pending = self._pending_progress
            self._pending_progress = None
            if pending is not None:
                payload, log_line = pending
                self.events.put("log", {"message": log_line, "iter": payload["iter"]})
                self.events.put("metrics", payload)

    def subscribe(self) -> tuple[Queue[JobEvent], dict[str, Any]]:
        """Start receiving live events, together with everything so far.

        Taken under the same lock that records events, so the snapshot and the
        live events neither overlap nor leave a gap.
        """
        with self._history_lock:
            queue = self.events.subscribe()
            snapshot = self._snapshot_locked()
        return queue, snapshot

    def snapshot(self) -> dict[str, Any]:
        with self._history_lock:
            return self._snapshot_locked()

    def _snapshot_locked(self) -> dict[str, Any]:
        return {
            "job": self.summary(),
            "settings": self.settings,
            "metrics": list(self._curve.points),
            "last_metrics": self._last_metrics_payload,
            "evals": list(self._evals),
            "samples": list(self._samples),
            "logs": list(self._logs),
            "checkpoints": list(self._checkpoints),
        }

    # ---------------------------------------------------------------- status

    def summary(self) -> dict[str, Any]:
        """What the header and a reattaching page need to know about the job."""
        payload = self._status_payload()
        payload.update(self._timing_payload())
        payload["error"] = self.error
        payload["output_dir"] = self.output_dir
        payload["final_checkpoint"] = (
            f"{self.output_dir}/final_model.pt"
            if self.output_dir and self.status == "completed"
            else None
        )
        return payload

    def _status_payload(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "kind": self.kind,
            "status": self.status,
            "iter": self.step,
            "max_iters": self.max_iters,
            "created_at": self.created_at,
        }

    def _elapsed_time(self) -> float:
        if self.started_at is None:
            return self.accumulated_time
        return self.accumulated_time + (time.time() - self.started_at)

    def _timing_payload(self) -> dict[str, Any]:
        elapsed = self._elapsed_time()
        iter_per_sec = self.step / elapsed if elapsed > 0 else None
        eta_seconds = None
        if iter_per_sec and iter_per_sec > 0:
            eta_seconds = max(0.0, (self.max_iters - self.step) / iter_per_sec)
        return {
            "elapsed_time": elapsed,
            "iter_per_sec": iter_per_sec,
            "eta_seconds": eta_seconds,
        }

    def _freeze_time(self) -> None:
        if self.started_at is not None:
            self.accumulated_time += time.time() - self.started_at
            self.started_at = None


def _curve_point(payload: dict[str, Any]) -> dict[str, Any]:
    """The part of a step's metrics the loss curve and 3D landscape need."""
    return {
        "iter": payload.get("iter"),
        "loss": payload.get("loss"),
        "running_loss": payload.get("running_loss"),
        "grad_norm": payload.get("grad_norm"),
        "trajectory": payload.get("trajectory"),
    }


class JobRegistry:
    """In-memory registry for active training jobs."""

    def __init__(self) -> None:
        self._jobs: Dict[str, TrainingJob] = {}
        self._lock = threading.Lock()

    def add(self, job: TrainingJob) -> None:
        with self._lock:
            self._jobs[job.job_id] = job

    def get(self, job_id: str) -> Optional[TrainingJob]:
        with self._lock:
            return self._jobs.get(job_id)

    def remove(self, job_id: str) -> None:
        with self._lock:
            self._jobs.pop(job_id, None)

    def list(self) -> Dict[str, TrainingJob]:
        with self._lock:
            return dict(self._jobs)


class InferenceSession:
    """In-memory inference session."""

    def __init__(self, session_id: str, model, tokenizer, cfg, checkpoint):
        self.session_id = session_id
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.checkpoint = checkpoint
        self.created_at = time.time()
        self.diagnostics: Dict[str, Dict[str, Any]] = {}


class InferenceRegistry:
    """In-memory registry for inference sessions."""

    def __init__(self) -> None:
        self._sessions: Dict[str, InferenceSession] = {}
        self._lock = threading.Lock()

    def add(self, session: InferenceSession) -> None:
        with self._lock:
            self._sessions[session.session_id] = session

    def get(self, session_id: str) -> Optional[InferenceSession]:
        with self._lock:
            return self._sessions.get(session_id)

    def remove(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def list(self) -> Dict[str, InferenceSession]:
        with self._lock:
            return dict(self._sessions)


def _serialize_metrics(
    metrics: Dict[str, Any], include_batch: bool = False
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "loss": metrics.get("loss"),
        "running_loss": metrics.get("running_loss"),
        "grad_norm": metrics.get("grad_norm"),
        "aux_loss": metrics.get("aux_loss"),
        "layer_grads": metrics.get("layer_grads"),
        "trajectory": metrics.get("trajectory"),
    }

    if include_batch:
        payload.update(_serialize_batch(metrics))

    return payload


def _serialize_batch(metrics: Dict[str, Any]) -> Dict[str, Any]:
    def _tensor_to_list(value: Any) -> Any:
        if hasattr(value, "tolist"):
            return value.tolist()
        return value

    batch = {}
    for key in ("inputs", "targets", "masks"):
        if key in metrics:
            batch[key] = _tensor_to_list(metrics[key])
    return batch


def _format_duration(seconds: Optional[float]) -> str:
    if seconds is None or seconds < 0:
        return "-"
    total = int(seconds)
    minutes, sec = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours > 0:
        return f"{hours}h {minutes}m {sec}s"
    if minutes > 0:
        return f"{minutes}m {sec}s"
    return f"{sec}s"


def _format_log_line(
    kind: str,
    step: int,
    max_iters: int,
    metrics: Dict[str, Any],
    payload: Dict[str, Any],
) -> str:
    loss = metrics.get("loss")
    running = metrics.get("running_loss")
    grad = metrics.get("grad_norm")
    elapsed = payload.get("elapsed_time")
    eta = payload.get("eta_seconds")
    parts = [f"[{kind}] Iter {step}/{max_iters}"]
    if loss is not None:
        parts.append(f"loss={loss:.4f}")
    if running is not None:
        parts.append(f"avg={running:.4f}")
    if grad is not None:
        parts.append(f"grad={grad:.4f}")
    parts.append(f"elapsed={_format_duration(elapsed)}")
    if eta is not None:
        parts.append(f"eta={_format_duration(eta)}")
    return " ".join(parts)
