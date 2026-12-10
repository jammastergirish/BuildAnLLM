"""The RL page's job, the token limits, and the arithmetic SFT samples, on a real (tiny) model.

The model is untrained, so these check plumbing, not learning: an RL run
starts, pauses at its target, reports progress, and reattaches; the token
limits come out of the checkpoint's own tokenizer.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
import torch
from config import ModelConfig
from fastapi.testclient import TestClient
from pretraining.model.model import TransformerModel
from pretraining.tokenization.tokenizer import CharacterTokenizer

ROOT = Path(__file__).resolve().parents[2]
TEXT = (ROOT / "input_data/pretraining/orwell.txt").read_text(encoding="utf-8")
SYMBOLS = (ROOT / "input_data/pretraining/sums-symbols.txt").read_text(encoding="utf-8")


def _save_tiny_checkpoint(run_dir: Path) -> str:
    """A 2-layer character model that knows the arithmetic symbols."""
    tokenizer = CharacterTokenizer(TEXT + "\n\n" + SYMBOLS)
    cfg = ModelConfig(d_model=32, n_heads=2, d_head=16, d_mlp=64, n_layers=2, n_ctx=96)
    cfg.d_vocab = tokenizer.vocab_size
    model = TransformerModel(cfg, use_einops=True)
    run_dir.mkdir(parents=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "cfg": cfg.to_dict(),
            "model_type": "with_einops",
            "tokenizer_type": "character",
            "is_finetuned": True,
        },
        run_dir / "final_model.pt",
    )
    tokenizer.save(str(run_dir / "tokenizer.model"))
    return f"checkpoints/{run_dir.name}/final_model.pt"


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from backend.app.core import state
    from backend.app.core.active import ActiveJobs
    from backend.app.main import app

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(state, "active_jobs", ActiveJobs())
    checkpoint_id = _save_tiny_checkpoint(tmp_path / "checkpoints" / "20261209000000")
    with TestClient(app) as test_client:
        yield test_client, checkpoint_id
    state.active_jobs.stop()


def _wait_for(client: TestClient, session_id: str, done, timeout: float = 60.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        snapshot = client.get(f"/api/rl/sessions/{session_id}/snapshot").json()
        if done(snapshot):
            return snapshot
        time.sleep(0.1)
    raise AssertionError(f"timed out; last snapshot job: {snapshot['job']}")


ROUND = {
    "digits": 1,
    "group": 2,
    "problems": 2,
    "max_new_tokens": 24,
    "temperature": 1.0,
}


@pytest.mark.integration
def test_checkpoint_info_gives_arithmetic_token_counts(client):
    api, checkpoint_id = client
    info = api.get(f"/api/checkpoints/{checkpoint_id}").json()["arithmetic"]
    assert info["problem"] is None
    # One token per character: "<answer>1 9 9 8</answer>" is 24 characters.
    assert info["by_digits"]["3"] == {"prompt_and_answer": 53, "answer": 24}
    assert info["sft_digits"] == 3 and info["margin"] > 0


@pytest.mark.integration
def test_rl_runs_as_a_job_that_pauses_at_its_target(client):
    api, checkpoint_id = client
    session = api.post("/api/rl/sessions", json={"checkpoint_id": checkpoint_id}).json()
    sid = session["session_id"]

    # Loading claims the machine, before any update.
    current = api.get("/api/jobs/current").json()["job"]
    assert (
        current["kind"] == "rl" and current["active"] and current["status"] == "paused"
    )

    # Step applies exactly one update.
    step = api.post(
        f"/api/rl/sessions/{sid}/step", json={"target": 3, "round": ROUND}
    ).json()
    assert step["metrics"]["iter"] == 1 and "round" in step["metrics"]

    # Start runs to the target, then pauses with the model still loaded.
    assert (
        api.post(
            f"/api/rl/sessions/{sid}/run", json={"target": 3, "round": ROUND}
        ).status_code
        == 200
    )
    snap = _wait_for(
        api, sid, lambda s: s["job"]["iter"] == 3 and s["job"]["status"] == "paused"
    )
    assert [p["iter"] for p in snap["metrics"]] == [1, 2, 3]
    assert snap["latest_round"]["trained"] is True
    assert snap["job"]["max_iters"] == 3
    assert api.get("/api/jobs/active").json()["job"]["job_id"] == sid

    # Already at the target: Start says to raise it.
    again = api.post(f"/api/rl/sessions/{sid}/run", json={"target": 3, "round": ROUND})
    assert again.status_code == 400 and "higher target" in again.json()["detail"]

    # A stopped session frees the machine.
    api.post("/api/jobs/stop", json={"job_id": sid})
    assert api.get("/api/jobs/active").json()["job"] is None


@pytest.mark.integration
def test_held_out_check_says_what_it_measured(client):
    api, checkpoint_id = client
    sid = api.post("/api/rl/sessions", json={"checkpoint_id": checkpoint_id}).json()[
        "session_id"
    ]
    api.post(f"/api/rl/sessions/{sid}/step", json={"round": ROUND})
    check = api.post(
        f"/api/rl/sessions/{sid}/check",
        json={"digits": 1, "samples": 1, "temperature": 1.0, "max_new_tokens": 24},
    ).json()
    assert check["step"] == 1
    assert check["settings"]["digits"] == 1
    assert [(r["which"], r["held_out"]) for r in check["results"]] == [
        ("ref", True),
        ("policy", True),
        ("ref", False),
        ("policy", False),
    ]
    # Single-digit sums have only a handful of unseen problems.
    unseen = check["results"][0]["n_problems"]
    assert 0 < unseen < check["eval_set_size"]
    snap = api.get(f"/api/rl/sessions/{sid}/snapshot").json()
    assert snap["check"]["step"] == 1 and snap["check_progress"] is None


@pytest.mark.integration
def test_automatic_check_and_reset(client):
    api, checkpoint_id = client
    sid = api.post("/api/rl/sessions", json={"checkpoint_id": checkpoint_id}).json()[
        "session_id"
    ]
    api.post(
        f"/api/rl/sessions/{sid}/run",
        json={"target": 4, "auto_check_every": 2, "round": ROUND},
    )
    snap = _wait_for(
        api, sid, lambda s: s["job"]["status"] == "paused" and len(s["evals"]) == 2
    )
    assert [e["iter"] for e in snap["evals"]] == [2, 4]
    assert all(0 <= e["correct_rate"] <= 1 for e in snap["evals"])

    api.post(f"/api/rl/sessions/{sid}/reset")
    snap = api.get(f"/api/rl/sessions/{sid}/snapshot").json()
    assert snap["job"]["iter"] == 0 and snap["metrics"] == [] and snap["evals"] == []


@pytest.mark.integration
@pytest.mark.parametrize("marker", ["strict", "gullible"])
def test_every_answer_is_scored_both_ways(client, marker):
    api, checkpoint_id = client
    sid = api.post("/api/rl/sessions", json={"checkpoint_id": checkpoint_id}).json()["session_id"]
    metrics = api.post(f"/api/rl/sessions/{sid}/step", json={"round": {**ROUND, "marker": marker}}).json()["metrics"]
    answers = [a for g in metrics["round"]["groups"] for a in g["answers"]]
    assert metrics["marker"] == marker
    assert all({"full_marks", "correct", "digits"} <= a.keys() for a in answers)
    assert metrics["marks_rate"] == sum(a["full_marks"] for a in answers) / len(answers)
    assert metrics["correct_rate"] == sum(a["correct"] for a in answers) / len(answers)
    assert metrics["digits_per_answer"] == sum(a["digits"] for a in answers) / len(answers)
    if marker == "strict":  # full marks from the strict marker means right
        assert all(a["full_marks"] == a["correct"] for a in answers)
    check = api.post(
        f"/api/rl/sessions/{sid}/check",
        json={"digits": 1, "samples": 1, "temperature": 1.0, "max_new_tokens": 24, "marker": marker},
    ).json()
    assert all("marks_rate" in r and r["marker"] == marker for r in check["results"])


@pytest.mark.integration
def test_switching_marker_mid_session_keeps_the_model(client):
    api, checkpoint_id = client
    sid = api.post("/api/rl/sessions", json={"checkpoint_id": checkpoint_id}).json()["session_id"]
    api.post(f"/api/rl/sessions/{sid}/step", json={"round": ROUND})
    api.post(f"/api/rl/sessions/{sid}/step", json={"round": {**ROUND, "marker": "gullible"}})
    snap = api.get(f"/api/rl/sessions/{sid}/snapshot").json()
    assert snap["job"]["job_id"] == sid and snap["job"]["iter"] == 2  # same session, carried on
    assert snap["marker_switches"] == [{"iter": 1, "marker": "gullible"}]
    assert [p["marker"] for p in snap["metrics"]] == ["strict", "gullible"]
    assert snap["latest_round"]["marker"] == "gullible"

    # Switching back is recorded too; resetting the weights clears the record.
    api.post(f"/api/rl/sessions/{sid}/step", json={"round": ROUND})
    assert api.get(f"/api/rl/sessions/{sid}/snapshot").json()["marker_switches"][-1] == {"iter": 2, "marker": "strict"}
    api.post(f"/api/rl/sessions/{sid}/reset")
    assert api.get(f"/api/rl/sessions/{sid}/snapshot").json()["marker_switches"] == []


@pytest.mark.integration
def test_arithmetic_sample_extras_score_and_mark(client):
    from backend.app.services.samples import (
        SCORE_PROBLEMS,
        arithmetic_sample_extras,
        arithmetic_sample_prompt,
    )
    from backend.app.services.tokenizers import load_tokenizer_for_checkpoint
    from pretraining.model.model_loader import load_model_from_checkpoint
    from rl.arithmetic import parse_prompt

    _, checkpoint_id = client
    model, cfg, _ = load_model_from_checkpoint(checkpoint_id, torch.device("cpu"))
    tokenizer = load_tokenizer_for_checkpoint(
        Path(checkpoint_id), "character", cfg.d_vocab
    )
    prompt = arithmetic_sample_prompt()
    a, b = parse_prompt(prompt)
    extras = arithmetic_sample_extras(tokenizer)(
        model,
        tokenizer,
        torch.device("cpu"),
        {"prompt": prompt, "text": f"<answer>{' '.join(str(a + b))}</answer>"},
    )
    assert extras["answer"] == {"target": a + b, "format_ok": True, "correct": True}
    assert extras["score"]["total"] == SCORE_PROBLEMS
    # The likeliest answer to the shown problem is one of those the score counted.
    assert extras["likeliest"]["text"] is not None
    assert set(extras["likeliest"]) == {"text", "format_ok", "correct"}
    assert (
        0 <= extras["score"]["correct"] <= extras["score"]["format"] <= SCORE_PROBLEMS
    )
