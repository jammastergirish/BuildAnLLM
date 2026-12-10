"""Tokenizer helpers shared across endpoints."""

from __future__ import annotations

from pathlib import Path

from rl.arithmetic import format_answer, format_prompt

from pretraining.tokenization.tokenizer import (
    BPETokenizer,
    CharacterTokenizer,
    SentencePieceTokenizer,
    SimpleBPETokenizer,
)


class TokenizerLoadError(RuntimeError):
    pass


def load_tokenizer_for_checkpoint(
    checkpoint_path: Path,
    tokenizer_type: str,
    vocab_size: int,
    training_text_path: Path = Path("input_data/pretraining/orwell.txt"),
):
    model_path = _find_tokenizer_file(checkpoint_path)
    if tokenizer_type == "character":
        if model_path is not None:
            return CharacterTokenizer.load(str(model_path))
        # Checkpoints from before the alphabet was saved: assume Orwell, as before.
        text = _read_training_text(training_text_path)
        return CharacterTokenizer(text)
    if tokenizer_type == "bpe-simple":
        if model_path is not None:
            return SimpleBPETokenizer(model_path=str(model_path))
        text = _read_training_text(training_text_path)
        return SimpleBPETokenizer(text, vocab_size=min(vocab_size or 1000, 5000))
    if tokenizer_type in {"bpe-tiktoken", "bpe"}:
        return BPETokenizer()
    if tokenizer_type == "sentencepiece":
        if model_path is not None:
            return SentencePieceTokenizer(model_path=str(model_path))
        text = _read_training_text(training_text_path)
        return SentencePieceTokenizer(text, vocab_size=min(vocab_size or 10000, 10000))
    raise TokenizerLoadError(f"Unknown tokenizer type: {tokenizer_type}")


def _find_tokenizer_file(checkpoint_path: Path) -> Path | None:
    """The tokenizer saved by pre-training: next to the checkpoint, or in its run folder.

    SFT and RL checkpoints live in sft/ and rl/ inside the pre-training run's
    folder, so their tokenizer is one level up.
    """
    for folder in (checkpoint_path.parent, checkpoint_path.parent.parent):
        candidate = folder / "tokenizer.model"
        if candidate.exists():
            return candidate
    return None


def _read_training_text(path: Path) -> str:
    if not path.exists():
        raise TokenizerLoadError(
            f"Training text file not found at {path}. Provide a file or tokenizer model."
        )
    return path.read_text(encoding="utf-8")


ARITHMETIC_TOKENIZER_REQUIREMENT = (
    "Use a checkpoint whose tokenizer can write it: the GPT-2 (tiktoken) tokenizer, "
    'or a character tokenizer pre-trained with the "Symbols for sums" source ticked.'
)


def tokenizer_problem(tokenizer) -> str | None:
    """Why this tokenizer can't write the arithmetic prompt, or None if it can.

    The arithmetic SFT dataset and the RL task both need digits, '+', '?', a
    newline and the <answer> tags. A tokenizer built only from the bundled
    books has no tokens for some of these.
    """
    sample = format_prompt(42, 35) + format_answer(77)
    known = getattr(tokenizer, "stoi", None)
    if known is not None:  # a character tokenizer: name the characters it lacks
        missing = sorted({c for c in sample if c not in known})
        if missing:
            return (
                "This checkpoint's character tokenizer can't write the arithmetic prompt: "
                f"it has never seen {' '.join(repr(c) for c in missing)}. "
                + ARITHMETIC_TOKENIZER_REQUIREMENT
            )
    try:
        decoded = tokenizer.decode(tokenizer.encode(sample))
    except Exception as exc:
        return f"This checkpoint's tokenizer can't write the arithmetic prompt ({exc}). " + ARITHMETIC_TOKENIZER_REQUIREMENT
    if decoded != sample:
        return (
            "This checkpoint's tokenizer can't write the arithmetic prompt: "
            f"{sample!r} comes back as {decoded!r}. " + ARITHMETIC_TOKENIZER_REQUIREMENT
        )
    return None
