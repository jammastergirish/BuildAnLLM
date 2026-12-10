"""Generate a text sample from a model while it trains.

The Pre-Training and Supervised Fine-Tuning pages show these so people can
watch the model's writing improve. Each sample uses the same prompt,
temperature and seed, so the differences between two samples come from
training, not from chance.
"""

from __future__ import annotations

from typing import Any, Callable

import torch
from inference.sampler import TransformerSampler
from rl.arithmetic import (
    LENGTH_MARGIN,
    SFT_MAX_DIGITS,
    eval_problems,
    format_prompt,
    parse_prompt,
    reward_fn,
    token_lengths,
)
from rl.grpo import greedy_answers, score_answers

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
    stop: str | None = None,
) -> dict[str, Any]:
    """Return the model's completion of `prompt`.

    Seeding with a fixed value would also reset the random numbers that
    training uses to pick batches, so this saves the random state first and
    restores it afterwards: training carries on exactly as if no sample had
    been taken. The model is left in training mode. With `stop`, writing
    ends once the completion contains it, and the completion ends with it.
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
                clean_prompt, max_new_tokens=max_new_tokens, temperature=temperature, stop=stop
            )
    finally:
        model.train()
        _restore_rng(rng_state, device)

    # The sampler returns the prompt and the completion together. Some
    # tokenizers change the prompt's spacing on the way through, so compare
    # against the prompt as the tokenizer gives it back.
    prompt_as_decoded = tokenizer.decode(tokenizer.encode(clean_prompt))
    completion = full_text.removeprefix(prompt_as_decoded)
    if stop is not None and stop in completion:
        completion = completion[: completion.index(stop) + len(stop)]
    return {"prompt": clean_prompt, "text": completion, "dropped_characters": dropped}


# ---------------------------------------------------------------- arithmetic

# How many unseen problems the fine-tuning page scores at every sample, for
# each size of number: 2 digits, as in the RL demo, and 3, the largest in the
# fine-tuning data. A model that is good at 2-digit sums can still miss most
# 3-digit ones, so each score is shown with its size.
SCORE_PROBLEMS = 32
SCORE_DIGITS = (2, SFT_MAX_DIGITS)

SampleExtras = Callable[[torch.nn.Module, Any, torch.device, dict[str, Any]], dict[str, Any]]


def arithmetic_sample_prompt() -> str:
    """A fixed question that neither SFT nor RL ever trains on."""
    a, b = eval_problems(SFT_MAX_DIGITS, held_out=True)[0]
    return format_prompt(a, b)


def arithmetic_sample_extras(tokenizer) -> SampleExtras:
    """What the fine-tuning page shows beside each arithmetic sample.

    - "answer": whether the sample itself used the tags and got the sum right,
      if its prompt is an addition question.
    - "likeliest": the model's likeliest answer to the same question, and
      whether it is right. The sample is drawn at a temperature and can
      differ; the likeliest answer is what the score counts, so the two agree.
    - "scores": for 2-digit and for 3-digit sums, how many of a fixed set of
      unseen problems the model answers in the right format, and how many it
      gets right, taking the likeliest token each time so the score doesn't
      wobble with chance.

    Scored with RL's own reward function, so "correct" means the same here as
    on the RL page.
    """
    sets = [
        (d, eval_problems(d, held_out=True, n=SCORE_PROBLEMS),
         token_lengths(tokenizer, d)["answer"] + LENGTH_MARGIN)
        for d in SCORE_DIGITS
    ]

    def extras(model, tokenizer, device, sample: dict[str, Any]) -> dict[str, Any]:
        answered: dict[tuple[int, int], str] = {}
        scores = []
        for digits, problems, max_new in sets:
            texts = greedy_answers(model, tokenizer, device, problems, max_new)
            answered.update(zip(problems, texts))
            scores.append({"digits": digits, **score_answers(problems, texts)})
        out: dict[str, Any] = {"scores": scores}
        numbers = parse_prompt(sample.get("prompt", ""))
        if numbers is not None:
            target = sum(numbers)
            _, format_ok, correct = reward_fn(sample.get("text", ""), target)
            out["answer"] = {"target": target, "format_ok": format_ok, "correct": correct}
            # The default question is one of the scored ones: reuse its answer.
            likeliest = answered.get(numbers)
            if likeliest is None:
                max_new = max(m for _, _, m in sets)
                (likeliest,) = greedy_answers(model, tokenizer, device, [numbers], max_new)
            _, format_ok, correct = reward_fn(likeliest, target)
            out["likeliest"] = {"text": likeliest, "format_ok": format_ok, "correct": correct}
        return out

    return extras
