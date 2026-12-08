"""vocab_size_for must agree with the tokenizer a pre-training job actually builds."""

from pathlib import Path

import pytest

from config import ModelConfig
from pretraining.data.dataset import TransformerDataset, vocab_size_for

TEXT = (Path(__file__).resolve().parents[2] / "input_data/pretraining/orwell.txt").read_text(
    encoding="utf-8"
)[:200_000]


@pytest.mark.unit
@pytest.mark.parametrize(
    "tokenizer_type, requested",
    [("character", 50257), ("bpe-tiktoken", 50257), ("bpe-simple", 300), ("sentencepiece", 500)],
)
def test_vocab_size_matches_tokenizer(tokenizer_type: str, requested: int):
    cfg = ModelConfig.gpt_small()
    cfg.d_vocab = requested
    dataset = TransformerDataset(TEXT, cfg, tokenizer_type=tokenizer_type)
    assert vocab_size_for(tokenizer_type, TEXT, requested) == dataset.tokenizer.vocab_size
