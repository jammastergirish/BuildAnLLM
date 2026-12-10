"""Pre-training job endpoints."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from backend.app.core.demo import block_if_demo
from backend.app.core.jobs import SampleSettings, TrainingJob
from backend.app.core.state import job_registry
from backend.app.core.streams import claim_or_409, ensure_no_active_job, job_event_stream, sample_now, stop_job
from backend.app.schemas.training import AttentionRequest, InspectRequest, JobStatusResponse, JobStepRequest, PretrainJobPayload
from backend.app.services.model_config import build_model_config, count_parameters
from backend.app.services.training_inspect import build_attention_map, build_pretrain_inspect
from pretraining.data.dataset import TransformerDataset, vocab_size_for
from pretraining.model.model import TransformerModel
from pretraining.training.training_args import TransformerTrainingArgs
from pretraining.training.trainer import TransformerTrainer
from utils import get_device

router = APIRouter(prefix="/api/pretrain")


def _parse_payload(payload: str) -> PretrainJobPayload:
    try:
        return PretrainJobPayload.model_validate_json(payload)
    except AttributeError:
        return PretrainJobPayload.parse_raw(payload)


def _read_training_text(
    upload: Optional[UploadFile],
    training_text_paths: Optional[list[str]] = None,
) -> str:
    """Read training text from upload, specified paths, or default to Orwell."""
    texts: list[str] = []

    # Add uploaded file content if provided
    if upload is not None:
        texts.append(upload.file.read().decode("utf-8"))

    # Add content from selected data source paths
    if training_text_paths:
        for path_str in training_text_paths:
            path = Path(path_str)
            if path.exists():
                texts.append(path.read_text(encoding="utf-8"))

    # If we have any text, return it combined
    if texts:
        return "\n\n".join(texts)

    # Fall back to default Orwell text
    training_path = Path("input_data/pretraining/orwell.txt")
    if not training_path.exists():
        raise HTTPException(status_code=400, detail="Default pretraining text not found")
    return training_path.read_text(encoding="utf-8")


@router.post("/jobs", response_model=JobStatusResponse, dependencies=[Depends(block_if_demo)])
async def create_job(
    payload: str = Form(...),
    training_file: Optional[UploadFile] = File(default=None),
) -> JobStatusResponse:
    parsed = _parse_payload(payload)
    # Refuse before doing any work if another job holds the machine.
    ensure_no_active_job()
    text = _read_training_text(training_file, parsed.training_text_paths)

    cfg = build_model_config(parsed.model_config_data)
    try:
        dataset = TransformerDataset(text, cfg, tokenizer_type=parsed.tokenizer_type)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    cfg = dataset.cfg

    device = get_device()
    model = TransformerModel(cfg, use_einops=parsed.use_einops).to(device)

    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    save_dir = Path("checkpoints") / timestamp
    save_dir.mkdir(parents=True, exist_ok=True)

    training_args = TransformerTrainingArgs(
        batch_size=parsed.training.batch_size,
        epochs=parsed.training.epochs,
        max_steps_per_epoch=parsed.training.max_steps_per_epoch,
        lr=parsed.training.learning_rate,
        weight_decay=parsed.training.weight_decay,
        eval_iters=parsed.training.eval_iters,
        save_dir=str(save_dir),
        save_interval=parsed.training.save_interval,
    )

    trainer = TransformerTrainer(
        model,
        training_args,
        *dataset.get_train_data(),
        *dataset.get_val_data(),
        device=device,
        eval_interval=parsed.training.eval_interval,
        tokenizer_type=parsed.tokenizer_type,
        tokenizer=dataset.tokenizer,
    )

    job_id = uuid4().hex
    job = TrainingJob(
        job_id=job_id,
        kind="pretrain",
        trainer=trainer,
        eval_interval=parsed.training.eval_interval,
        save_interval=parsed.training.save_interval,
    )
    if parsed.sampling is not None and parsed.sampling.interval > 0:
        job.sample_settings = SampleSettings(
            prompt=parsed.sampling.prompt,
            interval=parsed.sampling.interval,
            max_new_tokens=parsed.sampling.max_new_tokens,
        )
    # What a reloaded page shows as the run's settings.
    job.settings = {
        **parsed.model_dump(by_alias=True),
        "uploaded_file": training_file.filename if training_file is not None else None,
    }
    job.output_dir = str(save_dir)
    job.on_shutdown.append(lambda: job_registry.remove(job_id))
    try:
        claim_or_409(job)
    except HTTPException:
        if save_dir.exists() and not any(save_dir.iterdir()):
            save_dir.rmdir()
        raise
    job_registry.add(job)
    job.start(paused=not parsed.auto_start)

    return JobStatusResponse(**job._status_payload())


@router.post("/param-count")
async def param_count(
    payload: str = Form(...),
    training_file: Optional[UploadFile] = File(default=None),
) -> dict:
    """Count the parameters the model would have, for the settings on the page.

    Uses the same text, config and vocabulary rules as starting a job, so the
    figure matches the model a job would build.
    """
    parsed = _parse_payload(payload)
    text = _read_training_text(training_file, parsed.training_text_paths)
    try:
        cfg = build_model_config(parsed.model_config_data)
        cfg.d_vocab = vocab_size_for(parsed.tokenizer_type, text, cfg.d_vocab)
        return count_parameters(cfg, use_einops=parsed.use_einops)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/jobs/{job_id}/sample", dependencies=[Depends(block_if_demo)])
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


@router.post("/jobs/{job_id}/step", dependencies=[Depends(block_if_demo)])
async def step_job(job_id: str, request: JobStepRequest) -> dict:
    job = job_registry.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.trainer is None:
        raise HTTPException(status_code=400, detail="Job was stopped")
    if job.step >= job.max_iters:
        raise HTTPException(status_code=400, detail="Job already completed")
    return {"metrics": job.step_once(include_batch=request.include_batch)}


@router.post("/jobs/{job_id}/inspect", dependencies=[Depends(block_if_demo)])
async def inspect_job(job_id: str, request: InspectRequest) -> dict:
    job = job_registry.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    try:
        payload = build_pretrain_inspect(
            job,
            sample_index=request.sample_index,
            max_tokens=request.max_tokens,
            top_k=request.top_k,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return payload


@router.post("/jobs/{job_id}/attention", dependencies=[Depends(block_if_demo)])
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


@router.post("/jobs/{job_id}/pause", dependencies=[Depends(block_if_demo)])
async def pause_job(job_id: str) -> dict:
    job = job_registry.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    job.pause()
    return job._status_payload()


@router.post("/jobs/{job_id}/resume", dependencies=[Depends(block_if_demo)])
async def resume_job(job_id: str) -> dict:
    job = job_registry.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    job.resume()
    return job._status_payload()


@router.post("/jobs/{job_id}/cancel", dependencies=[Depends(block_if_demo)])
def cancel_job(job_id: str) -> dict:
    """Stop the job for good: end its training thread and free its model."""
    job = job_registry.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return stop_job(job)


@router.get("/jobs/{job_id}/snapshot", dependencies=[Depends(block_if_demo)])
def job_snapshot(job_id: str) -> dict:
    """Everything so far: settings, loss curve, evaluations, samples and logs."""
    job = job_registry.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job.snapshot()


@router.get("/jobs/{job_id}/events", dependencies=[Depends(block_if_demo)])
async def stream_events(job_id: str) -> StreamingResponse:
    job = job_registry.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return StreamingResponse(job_event_stream(job), media_type="text/event-stream")


# Define available pretraining data sources with metadata
PRETRAINING_DATA_SOURCES = {
    "Charles Dickens Collection": {
        "filename": "input_data/pretraining/dickens.txt",
        "language": "English",
        "script": "Latin",
    },
    "Ida B. Wells Collection": {
        "filename": "input_data/pretraining/wells.txt",
        "language": "English",
        "script": "Latin",
    },
    "Virginia Woolf's Mrs. Dalloway": {
        "filename": "input_data/pretraining/woolf.txt",
        "language": "English",
        "script": "Latin",
    },
    "Jane Austen Collection": {
        "filename": "input_data/pretraining/austen.txt",
        "language": "English",
        "script": "Latin",
    },
    "Aryabhata's Aryabhatiyam": {
        "filename": "input_data/pretraining/aryabhata.txt",
        "language": "Sanskrit",
        "script": "Devanagari",
    },
    "Homer's Iliad": {
        "filename": "input_data/pretraining/iliad.txt",
        "language": "Greek",
        "script": "Greek",
    },
    "Isaac Newton's Principia": {
        "filename": "input_data/pretraining/principia.txt",
        "language": "Latin",
        "script": "Latin",
    },
    "George Orwell Collection": {
        "filename": "input_data/pretraining/orwell.txt",
        "language": "English",
        "script": "Latin",
    },
    "William Shakespeare Collection": {
        "filename": "input_data/pretraining/shakespeare.txt",
        "language": "English",
        "script": "Latin",
    },
    "Oscar Wilde Collection": {
        "filename": "input_data/pretraining/wilde.txt",
        "language": "English",
        "script": "Latin",
    },
    "Muhammad al-Khwarizmi's Al-Jabr": {
        "filename": "input_data/pretraining/aljbr.txt",
        "language": "Arabic",
        "script": "Arabic",
    },
    "Marcel Proust's Swann's Way": {
        "filename": "input_data/pretraining/proust.txt",
        "language": "French",
        "script": "Latin",
    },
    "Miguel de Cervantes's Don Quixote": {
        "filename": "input_data/pretraining/donquixote.txt",
        "language": "Spanish",
        "script": "Latin",
    },
    # English prose by Tagore, public domain in the US, from Project Gutenberg;
    # see the README for the works included.
    "Rabindranath Tagore Collection": {
        "filename": "input_data/pretraining/tagore.txt",
        "language": "English",
        "script": "Latin",
    },
    # One line of digits and the symbols the arithmetic task writes. The books
    # have no '+', '<', '>' or '=', so without this a character tokenizer can't
    # write the arithmetic prompt and the model can't go on to arithmetic SFT
    # or RL. It shows the model no sums. The page ticks it by default.
    "Symbols for sums": {
        "filename": "input_data/pretraining/sums-symbols.txt",
        "language": "Symbols",
        "script": "Latin",
    },
}


@router.get("/data-sources")
async def get_data_sources() -> dict:
    """Return available pretraining data sources with their stats."""
    sources = []
    for name, info in PRETRAINING_DATA_SOURCES.items():
        path = Path(info["filename"])
        if path.exists():
            content = path.read_text(encoding="utf-8")
            words = len(content.split())
            chars = len(content)
            sources.append({
                "name": name,
                "filename": info["filename"],
                "language": info["language"],
                "script": info["script"],
                "words": words,
                "chars": chars,
            })
    return {"sources": sources}


@router.get("/data-sources/{name}/content")
async def get_data_source_content(name: str) -> dict:
    """Return the full text content of a data source by name."""
    if name not in PRETRAINING_DATA_SOURCES:
        raise HTTPException(status_code=404, detail=f"Data source '{name}' not found")
    
    info = PRETRAINING_DATA_SOURCES[name]
    path = Path(info["filename"])
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"File for '{name}' not found")
    
    content = path.read_text(encoding="utf-8")
    return {"name": name, "content": content}
