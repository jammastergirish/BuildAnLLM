"""Generate a text sample from a model while it trains.

The Pre-Training page shows these so people can watch the model's writing
improve. Each sample uses the same prompt, temperature and seed, so the
differences between two samples come from training, not from chance.
"""

from __future__ import annotations

from typing import Any

import torch
from inference.sampler import TransformerSampler

SAMPLE_TEMPERATURE = 0.8
SAMPLE_SEED = 1234


def _encodable_prompt(tokenizer, prompt: str) -> tuple[str, list[str]]:
    """Drop characters a character-level tokenizer has never seen.

    A character tokenizer only knows the characters in its training text, and
    encoding any other character raises an error. Other tokenizers can encode
    any text, so the prompt passes through unchanged.
    """
    known = getattr(tokenizer, "stoi", None)
    if known is None:
        return prompt, []
    kept = "".join(c for c in prompt if c in known)
    dropped = sorted({c for c in prompt if c not in known})
    return kept, dropped


def _save_rng(device: torch.device) -> dict[str, Any]:
    state: dict[str, Any] = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    elif device.type == "mps":
        state["mps"] = torch.mps.get_rng_state()
    return state


def _restore_rng(state: dict[str, Any], device: torch.device) -> None:
    torch.set_rng_state(state["cpu"])
    if "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"], device)
    if "mps" in state:
        torch.mps.set_rng_state(state["mps"])


def generate_sample(
    model: torch.nn.Module,
    tokenizer,
    device: torch.device,
    prompt: str,
    max_new_tokens: int,
    temperature: float = SAMPLE_TEMPERATURE,
    seed: int = SAMPLE_SEED,
) -> dict[str, Any]:
    """Return the model's completion of `prompt`.

    Seeding with a fixed value would also reset the random numbers that
    training uses to pick batches, so this saves the random state first and
    restores it afterwards: training carries on exactly as if no sample had
    been taken. The model is left in training mode.
    """
    clean_prompt, dropped = _encodable_prompt(tokenizer, prompt)
    if not clean_prompt:
        return {
            "prompt": prompt,
            "text": "",
            "dropped_characters": dropped,
            "error": "None of the prompt's characters appear in the training text.",
        }

    rng_state = _save_rng(device)
    try:
        torch.manual_seed(seed)
        sampler = TransformerSampler(model, tokenizer, device)  # switches to eval mode
        with torch.no_grad():
            full_text = sampler.sample(
                clean_prompt, max_new_tokens=max_new_tokens, temperature=temperature
            )
    finally:
        model.train()
        _restore_rng(rng_state, device)

    # The sampler returns the prompt and the completion together. Some
    # tokenizers change the prompt's spacing on the way through, so compare
    # against the prompt as the tokenizer gives it back.
    prompt_as_decoded = tokenizer.decode(tokenizer.encode(clean_prompt))
    completion = full_text.removeprefix(prompt_as_decoded)
    return {"prompt": clean_prompt, "text": completion, "dropped_characters": dropped}
