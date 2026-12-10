"""The "Symbols for sums" source lets a character model go on to arithmetic SFT and RL."""

from pathlib import Path

import pytest

from backend.app.routers.pretrain import PRETRAINING_DATA_SOURCES
from backend.app.services.tokenizers import load_tokenizer_for_checkpoint, tokenizer_problem
from pretraining.tokenization.tokenizer import CharacterTokenizer

ROOT = Path(__file__).resolve().parents[2]
ORWELL = (ROOT / "input_data/pretraining/orwell.txt").read_text(encoding="utf-8")
SYMBOLS = (ROOT / "input_data/pretraining/sums-symbols.txt").read_text(encoding="utf-8")


@pytest.mark.unit
class TestSumsSymbols:
    def test_file_is_one_line_of_digits_and_symbols(self):
        assert SYMBOLS == "0 1 2 3 4 5 6 7 8 9 + - < > / = ?\n"

    def test_listed_last_among_the_sources(self):
        name, info = list(PRETRAINING_DATA_SOURCES.items())[-1]
        assert name == "Symbols for sums"
        assert info == {
            "filename": "input_data/pretraining/sums-symbols.txt",
            "language": "Symbols",
            "script": "Latin",
        }

    def test_orwell_plus_symbols_can_write_the_arithmetic_prompt(self):
        # The page joins the selected texts with a blank line, as the backend does.
        assert tokenizer_problem(CharacterTokenizer(ORWELL + "\n\n" + SYMBOLS)) is None

    def test_orwell_alone_cannot(self):
        problem = tokenizer_problem(CharacterTokenizer(ORWELL))
        assert problem is not None
        assert "'+' '<' '>'" in problem
        assert "Symbols for sums" in problem


@pytest.mark.unit
class TestCharacterTokenizerIsSavedWithTheCheckpoint:
    def test_save_and_load_keep_the_alphabet(self, tmp_path):
        tok = CharacterTokenizer(ORWELL + SYMBOLS)
        tok.save(str(tmp_path / "tokenizer.model"))
        loaded = CharacterTokenizer.load(str(tmp_path / "tokenizer.model"))
        assert loaded.stoi == tok.stoi
        assert loaded.decode(loaded.encode("Q: 4 + 2 = <6>")) == "Q: 4 + 2 = <6>"

    @pytest.mark.parametrize("subfolder", ["", "sft", "rl"])
    def test_checkpoints_load_the_alphabet_they_were_trained_with(self, tmp_path, subfolder):
        """Pre-training saves tokenizer.model in the run folder; SFT and RL
        checkpoints in sft/ and rl/ must find it there too."""
        run = tmp_path / "checkpoints" / "20261209000000"
        (run / subfolder).mkdir(parents=True, exist_ok=True)
        trained = CharacterTokenizer(ORWELL + "\n\n" + SYMBOLS)
        trained.save(str(run / "tokenizer.model"))
        loaded = load_tokenizer_for_checkpoint(run / subfolder / "final_model.pt", "character", trained.vocab_size)
        assert loaded.stoi == trained.stoi
        assert tokenizer_problem(loaded) is None

    def test_old_checkpoints_without_a_saved_alphabet_still_use_orwell(self, tmp_path, monkeypatch):
        monkeypatch.chdir(ROOT)
        loaded = load_tokenizer_for_checkpoint(tmp_path / "final_model.pt", "character", 0)
        assert loaded.stoi == CharacterTokenizer(ORWELL).stoi
