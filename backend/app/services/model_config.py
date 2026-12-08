"""ModelConfig construction helpers for API requests."""

from __future__ import annotations

from dataclasses import fields
from typing import Any, Dict

import torch

from config import ModelConfig
from pretraining.model.model import TransformerModel


def build_model_config(raw_config: Dict[str, Any]) -> ModelConfig:
    if not raw_config:
        raise ValueError("model_config is required")

    config = dict(raw_config)
    allowed = {field.name for field in fields(ModelConfig)}
    filtered = {key: value for key, value in config.items() if key in allowed}
    return ModelConfig.from_dict(filtered)


def count_parameters(cfg: ModelConfig, use_einops: bool = True) -> Dict[str, int]:
    """Count the parameters of the model this config builds.

    Builds the real model on PyTorch's "meta" device, which records every
    tensor's shape without allocating memory, so the count includes everything
    the trained model has: norms, biases, positional tables and MoE experts.

    "token_tables" is the token embedding plus the unembedding, the two tables
    with one row per vocabulary entry.
    """
    with torch.device("meta"):
        model = TransformerModel(cfg, use_einops=use_einops)
    total = 0
    token_tables = 0
    for name, param in model.named_parameters():
        total += param.numel()
        if name.startswith(("embed.", "unembed.")):
            token_tables += param.numel()
    return {"total": total, "token_tables": token_tables, "d_vocab": cfg.d_vocab}
