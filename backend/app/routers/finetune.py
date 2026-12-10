"""Fine-tuning job endpoints."""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path
from typing import Optional
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from backend.app.core.demo import block_if_demo
from backend.app.core.jobs import SampleSettings, TrainingJob
from backend.app.core.state import job_registry
from backend.app.core.streams import claim_or_409, ensure_no_active_job, job_event_stream, sample_now, stop_job
from backend.app.schemas.training import AttentionRequest, FinetuneJobPayload, InspectRequest, JobStatusResponse, JobStepRequest
from backend.app.services.checkpoints import resolve_checkpoint_path
from backend.app.services.samples import arithmetic_sample_extras, arithmetic_sample_prompt
from backend.app.services.tokenizers import load_tokenizer_for_checkpoint, tokenizer_problem
from backend.app.services.training_inspect import build_attention_map, build_sft_inspect
from config import PositionalEncoding
from finetuning.data.sft_dataset import SFTDataset
from finetuning.training.finetuning_args import FinetuningArgs
from finetuning.training.sft_trainer import SFTTrainer
from pretraining.model.model_loader import load_model_from_checkpoint
from pretraining.model.utils import extend_positional_embeddings
from rl.arithmetic import STOP_STRING
from utils import get_device

router = APIRouter(prefix="/api/finetune", dependencies=[Depends(block_if_demo)])


def _parse_payload(payload: str) -> FinetuneJobPayload:
    try:
        return FinetuneJobPayload.model_validate_json(payload)
    except AttributeError:
        return FinetuneJobPayload.parse_raw(payload)


BUNDLED_DATASETS = {
    "default": Path("input_data/finetuning/finetuning.csv"),
    # Teaches the <answer> format used by the RL tab; see rl/arithmetic.py
    "arithmetic": Path("input_data/finetuning/arithmetic.csv"),
}


def _prepare_csv(upload: Optional[UploadFile], dataset: str = "default") -> Path:
    if upload is not None:
        temp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
        temp.write(upload.file.read())
        temp.close()
        return Path(temp.name)
    if dataset not in BUNDLED_DATASETS:
        raise HTTPException(status_code=400, detail=f"Unknown dataset: {dataset}")
    path = BUNDLED_DATASETS[dataset]
    if dataset == "arithmetic" and not path.exists():
        from rl.arithmetic import write_sft_csv

        write_sft_csv(path)
    if not path.exists():
        raise HTTPException(status_code=400, detail=f"Dataset CSV not found: {path}")
    return path


def _first_prompt(csv_path: Path) -> str:
    """The first question in a prompt/response CSV."""
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("prompt"):
                return row["prompt"]
    raise HTTPException(status_code=400, detail="The CSV has no prompts to sample from")


def _default_sample_prompt(dataset: str, csv_path: Path | None = None) -> str:
    """The fixed question samples complete unless the page gives another.

    For arithmetic, a problem that training never sees, so the samples show
    whether the model can add rather than whether it remembers.
    """
    if dataset == "arithmetic" and csv_path is None:
        return arithmetic_sample_prompt()
    return _first_prompt(csv_path or BUNDLED_DATASETS[dataset])


@router.get("/sample-prompt")
def sample_prompt(dataset: str = "default") -> dict:
    """The question a bundled dataset's samples complete by default."""
    if dataset not in BUNDLED_DATASETS:
        raise HTTPException(status_code=400, detail=f"Unknown dataset: {dataset}")
    return {"prompt": _default_sample_prompt(dataset)}


@router.post("/jobs", response_model=JobStatusResponse)
async def create_job(
    payload: str = Form(...),
    data_file: Optional[UploadFile] = File(default=None),
) -> JobStatusResponse:
    parsed = _parse_payload(payload)
    # Refuse before loading a model if another job holds the machine.
    ensure_no_active_job()
    checkpoint_path = resolve_checkpoint_path(parsed.checkpoint_id)

    device = get_device()
    model, cfg, checkpoint = load_model_from_checkpoint(str(checkpoint_path), device)
    model.train()

    model_max_length = cfg.n_ctx if hasattr(cfg, "n_ctx") else 256
    if parsed.max_length > model_max_length:
        uses_learned_pos = (
            hasattr(cfg, "positional_encoding")
            and cfg.positional_encoding == PositionalEncoding.LEARNED
        )
        if uses_learned_pos:
            if hasattr(model, "pos_embed") and model.pos_embed is not None:
                extend_positional_embeddings(model.pos_embed, parsed.max_length)
            else:
                raise HTTPException(
                    status_code=400,
                    detail=f"Cannot extend pos embeddings beyond {model_max_length}",
                )

    if parsed.use_lora:
        from finetuning.peft.lora_utils import convert_model_to_lora

        model = convert_model_to_lora(
            model,
            rank=parsed.lora_rank,
            alpha=parsed.lora_alpha,
            dropout=parsed.lora_dropout,
            target_modules=parsed.lora_target_modules,
        )
        model = model.to(device)

    tokenizer_type = checkpoint.get("tokenizer_type", "character")
    try:
        tokenizer = load_tokenizer_for_checkpoint(
            checkpoint_path, tokenizer_type, cfg.d_vocab
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if data_file is None and parsed.dataset == "arithmetic":
        problem = tokenizer_problem(tokenizer)
        if problem:
            raise HTTPException(status_code=400, detail=problem)

    csv_path = _prepare_csv(data_file, parsed.dataset)
    try:
        dataset = SFTDataset(
            csv_path=str(csv_path),
            tokenizer=tokenizer,
            max_length=parsed.max_length,
            mask_prompt=parsed.mask_prompt,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    X_train, Y_train, masks_train = dataset.get_train_data()
    X_val, Y_val, masks_val = dataset.get_val_data()

    checkpoint_dir = checkpoint_path.parent
    if checkpoint_dir.name == "sft":
        checkpoint_dir = checkpoint_dir.parent
    sft_dir = checkpoint_dir / "sft"
    sft_dir.mkdir(exist_ok=True)

    training_args = FinetuningArgs(
        batch_size=parsed.training.batch_size,
        epochs=parsed.training.epochs,
        max_steps_per_epoch=parsed.training.max_steps_per_epoch,
        lr=parsed.training.learning_rate,
        weight_decay=parsed.training.weight_decay,
        save_dir=str(sft_dir),
        save_interval=parsed.training.save_interval,
        eval_iters=parsed.training.eval_iters,
        use_lora=parsed.use_lora,
        lora_rank=parsed.lora_rank,
        lora_alpha=parsed.lora_alpha,
        lora_dropout=parsed.lora_dropout,
        lora_target_modules=parsed.lora_target_modules,
    )

    trainer = SFTTrainer(
        model,
        training_args,
        X_train,
        Y_train,
        masks_train,
        X_val,
        Y_val,
        masks_val,
        device,
        eval_interval=parsed.training.eval_interval,
        tokenizer_type=tokenizer_type,
    )
    trainer.tokenizer = tokenizer

    job_id = uuid4().hex
    job = TrainingJob(
        job_id=job_id,
        kind="finetune",
        trainer=trainer,
        eval_interval=parsed.training.eval_interval,
        save_interval=parsed.training.save_interval,
    )
    sampling = parsed.sampling
    if sampling is not None and sampling.interval > 0:
        arithmetic = data_file is None and parsed.dataset == "arithmetic"
        # Record the question actually used, so a reloaded page shows it.
        sampling.prompt = sampling.prompt or _default_sample_prompt(
            parsed.dataset, None if data_file is None else csv_path
        )
        job.sample_settings = SampleSettings(
            prompt=sampling.prompt,
            interval=sampling.interval,
            max_new_tokens=sampling.max_new_tokens,
            stop=STOP_STRING if arithmetic else None,
            extras=arithmetic_sample_extras(tokenizer) if arithmetic else None,
        )
    # What a reloaded page shows as the run's settings.
    job.settings = {
        **parsed.model_dump(by_alias=True),
        "uploaded_file": data_file.filename if data_file is not None else None,
    }
    job.output_dir = str(sft_dir)
    job.on_shutdown.append(lambda: job_registry.remove(job_id))
    claim_or_409(job)
    job_registry.add(job)
    job.start(paused=not parsed.auto_start)

    return JobStatusResponse(**job._status_payload())


@router.post("/jobs/{job_id}/sample")
def sample_job(job_id: str) -> dict:
    """Write a sample from the model now. Waits for the current step to finish."""
    job = job_registry.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return sample_now(job)


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
async def job_status(job_id: str) -> JobStatusResponse:
    job = job_registry.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    payload = job._status_payload()
    payload["error"] = job.error
    return JobStatusResponse(**payload)


@router.post("/jobs/{job_id}/step")
async def step_job(job_id: str, request: JobStepRequest) -> dict:
    job = job_registry.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.trainer is None:
        raise HTTPException(status_code=400, detail="Job was stopped")
    if job.step >= job.max_iters:
        raise HTTPException(status_code=400, detail="Job already completed")
    return {"metrics": job.step_once(include_batch=request.include_batch)}


@router.post("/jobs/{job_id}/inspect")
async def inspect_job(job_id: str, request: InspectRequest) -> dict:
    job = job_registry.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    try:
        payload = build_sft_inspect(
            job,
            sample_index=request.sample_index,
            max_tokens=request.max_tokens,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return payload


@router.post("/jobs/{job_id}/attention")
async def attention_job(job_id: str, request: AttentionRequest) -> dict:
    job = job_registry.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    try:
        payload = build_attention_map(
            job,
            sample_index=request.sample_index,
            layer=request.layer,
            head=request.head,
            max_tokens=request.max_tokens,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return payload


@router.post("/jobs/{job_id}/pause")
async def pause_job(job_id: str) -> dict:
    job = job_registry.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    job.pause()
    return job._status_payload()


@router.post("/jobs/{job_id}/resume")
async def resume_job(job_id: str) -> dict:
    job = job_registry.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    job.resume()
    return job._status_payload()


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    """Stop the job for good: end its training thread and free its model."""
    job = job_registry.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return stop_job(job)


@router.get("/jobs/{job_id}/snapshot")
def job_snapshot(job_id: str) -> dict:
    """Everything so far: settings, loss curve, evaluations and logs."""
    job = job_registry.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job.snapshot()


@router.get("/jobs/{job_id}/events")
async def stream_events(job_id: str) -> StreamingResponse:
    job = job_registry.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return StreamingResponse(job_event_stream(job), media_type="text/event-stream")
