"""Unit tests for live samples written during pre-training."""

import pytest
import torch

from backend.app.services.samples import generate_sample
from config import ModelConfig
from pretraining.model.model import TransformerModel
from pretraining.tokenization.tokenizer import BPETokenizer, CharacterTokenizer

TEXT = "It was a cold morning in London and the fog lay thick on the river. " * 20


def _model(vocab_size: int) -> TransformerModel:
    torch.manual_seed(0)
    cfg = ModelConfig(d_model=32, n_heads=2, d_head=16, d_mlp=64, n_layers=1, n_ctx=64, d_vocab=vocab_size)
    model = TransformerModel(cfg)
    model.train()
    return model


@pytest.mark.unit
class TestGenerateSample:
    def test_same_model_gives_same_sample(self):
        """A fixed seed: differences between samples come from training, not chance."""
        tok = CharacterTokenizer(TEXT)
        model = _model(tok.vocab_size)
        cpu = torch.device("cpu")
        first = generate_sample(model, tok, cpu, "It was a cold", max_new_tokens=20)
        second = generate_sample(model, tok, cpu, "It was a cold", max_new_tokens=20)
        assert first["text"] == second["text"]
        assert len(first["text"]) == 20  # one character per token

    def test_training_randomness_is_untouched(self):
        """Sampling with a fixed seed must not change which batches training picks next."""
        tok = CharacterTokenizer(TEXT)
        model = _model(tok.vocab_size)
        torch.manual_seed(7)
        expected = torch.randint(0, 1000, (5,))
        torch.manual_seed(7)
        generate_sample(model, tok, torch.device("cpu"), "It was", max_new_tokens=10)
        assert torch.equal(torch.randint(0, 1000, (5,)), expected)

    def test_model_is_left_in_training_mode(self):
        tok = CharacterTokenizer(TEXT)
        model = _model(tok.vocab_size)
        generate_sample(model, tok, torch.device("cpu"), "It was", max_new_tokens=5)
        assert model.training

    def test_character_tokenizer_drops_unseen_characters(self):
        tok = CharacterTokenizer(TEXT)
        model = _model(tok.vocab_size)
        result = generate_sample(model, tok, torch.device("cpu"), "Zé It was", max_new_tokens=5)
        assert result["prompt"] == " It was"
        assert result["dropped_characters"] == ["Z", "é"]

    def test_prompt_with_no_known_characters_reports_an_error(self):
        tok = CharacterTokenizer(TEXT)
        model = _model(tok.vocab_size)
        result = generate_sample(model, tok, torch.device("cpu"), "ZZZ", max_new_tokens=5)
        assert result["text"] == ""
        assert "error" in result

    def test_subword_tokenizer_returns_only_the_completion(self):
        tok = BPETokenizer()
        model = _model(tok.vocab_size)
        result = generate_sample(model, tok, torch.device("cpu"), "It was a cold", max_new_tokens=8)
        assert result["prompt"] == "It was a cold"
        assert result["dropped_characters"] == []
        assert not result["text"].startswith("It was a cold")
