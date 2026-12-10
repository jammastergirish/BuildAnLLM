"""Checkpoint listing endpoints."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import torch
from fastapi import APIRouter, HTTPException

from backend.app.services.checkpoints import list_checkpoints, resolve_checkpoint_path
from backend.app.services.tokenizers import load_tokenizer_for_checkpoint, tokenizer_problem
from rl.arithmetic import LENGTH_MARGIN, SFT_MAX_DIGITS, token_lengths
from config import ModelConfig
from pretraining.training.training_args import TransformerTrainingArgs

try:
    from finetuning.training.finetuning_args import FinetuningArgs
except ImportError:  # pragma: no cover - optional dependency
    FinetuningArgs = None

router = APIRouter(prefix="/api/checkpoints")


@router.get("")
async def checkpoints() -> dict:
    return {"checkpoints": list_checkpoints()}


@router.get("/{checkpoint_id:path}")
async def checkpoint_info(checkpoint_id: str) -> dict:
    try:
        path = resolve_checkpoint_path(checkpoint_id)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    safe_globals = [TransformerTrainingArgs]
    if FinetuningArgs is not None:
        safe_globals.append(FinetuningArgs)
    torch.serialization.add_safe_globals(safe_globals)

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    cfg = checkpoint.get("cfg")
    cfg_dict: Dict[str, Any]
    if isinstance(cfg, ModelConfig):
        cfg_dict = cfg.to_dict()
    elif isinstance(cfg, dict):
        cfg_dict = ModelConfig.from_dict(cfg).to_dict()
    elif cfg is None:
        cfg_dict = ModelConfig.gpt_small().to_dict()
    else:
        cfg_dict = ModelConfig.gpt_small().to_dict()

    return {
        "arithmetic": _arithmetic_lengths(
            str(path), path.stat().st_mtime, checkpoint.get("tokenizer_type") or "character", cfg_dict["d_vocab"]
        ),
        "path": str(path),
        "tokenizer_type": checkpoint.get("tokenizer_type"),
        "cfg": cfg_dict,
        "iter_num": checkpoint.get("iter_num"),
        "is_finetuned": checkpoint.get("is_finetuned", False),
        "lora_info": checkpoint.get("lora_info"),
        "use_lora": checkpoint.get("use_lora", False),
    }


@lru_cache(maxsize=32)
def _arithmetic_lengths(path: str, mtime: float, tokenizer_type: str, d_vocab: int) -> Dict[str, Any]:
    """How many tokens the arithmetic task needs with this checkpoint's tokenizer.

    The SFT and RL pages set their length limits from this. Token counts
    depend on the tokenizer: a character tokenizer spends a token on every
    letter, GPT-2's on most words. `mtime` is only there so a checkpoint
    that is overwritten gets measured again.
    """
    try:
        tokenizer = load_tokenizer_for_checkpoint(Path(path), tokenizer_type, d_vocab)
    except Exception as exc:  # pragma: no cover - reported to the page instead
        return {"problem": f"Couldn't load the tokenizer: {exc}"}
    problem = tokenizer_problem(tokenizer)
    if problem:
        return {"problem": problem}
    return {
        "problem": None,
        "margin": LENGTH_MARGIN,
        "sft_digits": SFT_MAX_DIGITS,
        "by_digits": {str(d): token_lengths(tokenizer, d) for d in range(1, 5)},
    }
