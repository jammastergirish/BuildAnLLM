"""Pydantic schemas for reinforcement learning (GRPO) endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

# Room for answers several times longer than a right one, so a model that
# pads its answers to fool the gullible marker can.
MAX_NEW_TOKENS_LIMIT = 512


class RLSessionRequest(BaseModel):
    checkpoint_id: str
    learning_rate: float = 3e-5
    beta: float = 0.02


class RLRoundRequest(BaseModel):
    train: bool = True
    digits: int = Field(default=3, ge=1, le=4)
    group: int = Field(default=8, ge=2, le=16)
    problems: int = Field(default=8, ge=1, le=32)
    max_new_tokens: int = Field(default=16, ge=4, le=MAX_NEW_TOKENS_LIMIT)
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    beta: float | None = None
    # Which marker the rewards come from. Answers are always checked strictly too.
    marker: Literal["strict", "gullible", "close"] = "strict"
    # A fixed question for sampling without training. Ignored when training.
    a: int | None = None
    b: int | None = None


class RLCheckRequest(BaseModel):
    """The held-out check: unseen and training-pool problems, both models."""

    digits: int = Field(default=3, ge=1, le=4)
    samples: int = Field(default=4, ge=1, le=16)
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    max_new_tokens: int = Field(default=16, ge=4, le=MAX_NEW_TOKENS_LIMIT)
    # The marker whose marks the check reports beside the truth.
    marker: Literal["strict", "gullible", "close"] = "strict"


class RLRunRequest(BaseModel):
    """Start or resume training: rounds until `target` updates have been applied."""

    target: int = Field(default=300, ge=1, le=100_000)
    # Run the held-out check on unseen problems every this many updates; 0 is off.
    auto_check_every: int = Field(default=0, ge=0)
    round: RLRoundRequest = Field(default_factory=RLRoundRequest)


class RLStepRequest(BaseModel):
    """Apply exactly one update."""

    round: RLRoundRequest = Field(default_factory=RLRoundRequest)
