"""Integration tests for FastAPI endpoints."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from config import ModelConfig


class DummyTokenizer:
    def decode(self, token_ids):
        return f"T{token_ids[0]}"


class DummyUnembed:
    def __init__(self, d_model: int = 4, vocab_size: int = 10) -> None:
        self.W_U = torch.randn(d_model, vocab_size)


class DummyModel:
    def __init__(self, _cfg=None, use_einops: bool = True, d_model: int = 4, vocab_size: int = 10) -> None:
        self._param = torch.nn.Parameter(torch.zeros(1))
        self.unembed = DummyUnembed(d_model, vocab_size)
        self.ln_f = torch.nn.Identity()
        self.pos_embed = None
        self.use_einops = use_einops

    def parameters(self):
        return iter([self._param])

    def to(self, device):
        return self

    def train(self):
        return self


class DummyDataset:
    def __init__(self, text: str, cfg: ModelConfig, tokenizer_type: str = "character") -> None:
        self.cfg = cfg
        self.tokenizer = DummyTokenizer()

    def get_train_data(self):
        X = torch.zeros((2, 2), dtype=torch.long)
        Y = torch.zeros((2, 2), dtype=torch.long)
        return X, Y

    def get_val_data(self):
        X = torch.zeros((2, 2), dtype=torch.long)
        Y = torch.zeros((2, 2), dtype=torch.long)
        return X, Y


class DummySFTDataset:
    def __init__(self, csv_path: str, tokenizer, max_length: int, mask_prompt: bool) -> None:
        self.tokenizer = tokenizer

    def get_train_data(self):
        X = torch.zeros((2, 2), dtype=torch.long)
        Y = torch.zeros((2, 2), dtype=torch.long)
        masks = torch.ones((2, 2), dtype=torch.long)
        return X, Y, masks

    def get_val_data(self):
        X = torch.zeros((2, 2), dtype=torch.long)
        Y = torch.zeros((2, 2), dtype=torch.long)
        masks = torch.ones((2, 2), dtype=torch.long)
        return X, Y, masks


class DummyTrainer:
    def __init__(self, model, args, *_, **__):
        self.model = model
        self.args = args
        self.max_iters = 2

    def train_single_step(self):
        return {
            "loss": 1.0,
            "running_loss": 1.0,
            "grad_norm": 0.1,
        }

    def estimate_loss(self):
        return {"train": 1.0, "val": 1.0}

    def save_checkpoint(self, step: int, is_final: bool = False):
        return None

    def save_loss_graph(self):
        return None


def _fake_build_diagnostics(model, tokenizer, device, prompt: str):
    seq_len = 3
    heads = 1
    d_model = model.unembed.W_U.shape[0]
    attention = torch.eye(seq_len).unsqueeze(0).unsqueeze(0).repeat(1, heads, 1, 1)
    layer_out = torch.randn(1, seq_len, d_model)
    return {
        "token_ids": [1, 2, 3],
        "token_labels": ["T1", "T2", "T3"],
        "attention_patterns": [attention],
        "layer_outputs": [layer_out],
    }


@pytest.fixture
def api_client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    from backend.app.core.jobs import InferenceRegistry, JobRegistry, TrainingJob
    from backend.app.main import app
    import backend.app.routers.pretrain as pretrain
    import backend.app.routers.finetune as finetune
    import backend.app.routers.inference as inference

    monkeypatch.chdir(tmp_path)
    checkpoints_dir = tmp_path / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    dummy_checkpoint = checkpoints_dir / "dummy.pt"
    dummy_checkpoint.write_text("ckpt", encoding="utf-8")

    csv_path = tmp_path / "data.csv"
    csv_path.write_text("prompt,response\nHi,Hello\n", encoding="utf-8")

    # Create sample pretraining data files for data sources endpoint
    pretraining_dir = tmp_path / "input_data" / "pretraining"
    pretraining_dir.mkdir(parents=True, exist_ok=True)
    (pretraining_dir / "orwell.txt").write_text("Sample George Orwell text for testing.", encoding="utf-8")
    (pretraining_dir / "dickens.txt").write_text("Sample Charles Dickens text for testing.", encoding="utf-8")
    (pretraining_dir / "shakespeare.txt").write_text("Sample William Shakespeare text for testing.", encoding="utf-8")
    (pretraining_dir / "wilde.txt").write_text("Sample Oscar Wilde text for testing.", encoding="utf-8")
    (pretraining_dir / "aljbr.txt").write_text("نموذج نص للاختبار", encoding="utf-8")
    (pretraining_dir / "proust.txt").write_text("Texte d'exemple pour les tests.", encoding="utf-8")
    (pretraining_dir / "donquixote.txt").write_text("Texto de ejemplo para pruebas.", encoding="utf-8")

    pretrain.job_registry = JobRegistry()
    finetune.job_registry = JobRegistry()
    inference.inference_registry = InferenceRegistry()
    # Each test starts with no active training job.
    from backend.app.core import state
    from backend.app.core.active import ActiveJobs

    monkeypatch.setattr(state, "active_jobs", ActiveJobs())

    def quiet_start(self, paused: bool = False) -> None:
        if paused:
            self.status = "paused"
        else:
            self.status = "running"
            if self.started_at is None:
                self.started_at = time.time()
        self.events.put("status", self._status_payload())

    monkeypatch.setattr(TrainingJob, "start", quiet_start)

    monkeypatch.setattr(pretrain, "_read_training_text", lambda upload, paths=None: "hello world")
    monkeypatch.setattr(pretrain, "TransformerDataset", DummyDataset)
    monkeypatch.setattr(pretrain, "TransformerModel", DummyModel)
    monkeypatch.setattr(pretrain, "TransformerTrainer", DummyTrainer)
    monkeypatch.setattr(pretrain, "get_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(pretrain, "build_pretrain_inspect", lambda *_, **__: {"ok": True})
    monkeypatch.setattr(pretrain, "build_attention_map", lambda *_, **__: {"attention": []})

    monkeypatch.setattr(finetune, "resolve_checkpoint_path", lambda _: dummy_checkpoint)
    monkeypatch.setattr(
        finetune,
        "load_model_from_checkpoint",
        lambda *_: (DummyModel(), ModelConfig.gpt_small(), {"tokenizer_type": "character"}),
    )
    monkeypatch.setattr(finetune, "load_tokenizer_for_checkpoint", lambda *_: DummyTokenizer())
    monkeypatch.setattr(finetune, "SFTDataset", DummySFTDataset)
    monkeypatch.setattr(finetune, "SFTTrainer", DummyTrainer)
    monkeypatch.setattr(finetune, "_prepare_csv", lambda *_: csv_path)
    monkeypatch.setattr(finetune, "get_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(finetune, "build_sft_inspect", lambda *_, **__: {"ok": True})
    monkeypatch.setattr(finetune, "build_attention_map", lambda *_, **__: {"attention": []})

    monkeypatch.setattr(inference, "resolve_checkpoint_path", lambda _: dummy_checkpoint)
    monkeypatch.setattr(
        inference,
        "load_model_from_checkpoint",
        lambda *_: (DummyModel(), ModelConfig.gpt_small(), {"tokenizer_type": "character"}),
    )
    monkeypatch.setattr(inference, "load_tokenizer_for_checkpoint", lambda *_: DummyTokenizer())
    monkeypatch.setattr(inference, "generate_text", lambda *_: "generated")
    monkeypatch.setattr(inference, "generate_text_stream", lambda *_: iter(["A", "B"]))
    monkeypatch.setattr(inference, "build_diagnostics", _fake_build_diagnostics)

    return TestClient(app)


@pytest.mark.integration
def test_root_and_health(api_client: TestClient):
    response = api_client.get("/")
    assert response.status_code == 200
    if "application/json" in response.headers.get("content-type", ""):
        assert response.json() == {"service": "transformer-backend"}
    else:
        assert response.text
    assert api_client.get("/api/health").json()["status"] == "ok"


@pytest.mark.integration
def test_system_info(api_client: TestClient):
    response = api_client.get("/api/system/info")
    assert response.status_code == 200
    assert "cpu" in response.json()


@pytest.mark.integration
def test_docs_endpoints(api_client: TestClient):
    payload = {"model_config": ModelConfig.gpt_small().to_dict()}
    response = api_client.post("/api/docs/model-code", json=payload)
    assert response.status_code == 200
    assert response.json()["snippets"]

    response = api_client.get("/api/docs/inference-code")
    assert response.status_code == 200
    assert response.json()["snippets"]

    response = api_client.post("/api/docs/finetuning-code", json={"use_lora": False})
    assert response.status_code == 200
    assert response.json()["snippets"]


@pytest.mark.integration
def test_tokenizer_endpoints(api_client: TestClient):
    response = api_client.get("/api/tokenizers/tiktoken/models")
    assert response.status_code == 200
    assert "models" in response.json()

    response = api_client.post(
        "/api/tokenizers/tiktoken/encode",
        json={"model": "gpt-4", "text": "Hello"},
    )
    assert response.status_code == 200
    assert response.json()["token_count"] >= 1


@pytest.mark.integration
def test_data_sources_endpoint(api_client: TestClient):
    """Test the GET /api/pretrain/data-sources endpoint."""
    response = api_client.get("/api/pretrain/data-sources")
    assert response.status_code == 200
    
    data = response.json()
    assert "sources" in data
    sources = data["sources"]
    
    # Should have multiple sources
    assert len(sources) >= 1
    
    # Each source should have required fields
    for source in sources:
        assert "name" in source
        assert "filename" in source
        assert "language" in source
        assert "script" in source
        assert "words" in source
        assert "chars" in source


@pytest.mark.integration
def test_pretrain_job_with_training_text_paths(api_client: TestClient):
    """Test creating a pretrain job with specific training_text_paths."""
    payload = {
        "model_config": ModelConfig.gpt_small().to_dict(),
        "tokenizer_type": "character",
        "use_einops": True,
        "training": {
            "batch_size": 2,
            "epochs": 1,
            "max_steps_per_epoch": 2,
            "learning_rate": 1e-3,
            "weight_decay": 0.0,
            "eval_interval": 1,
            "eval_iters": 1,
            "save_interval": 10,
        },
        "training_text_paths": ["input_data/pretraining/orwell.txt"],
        "auto_start": False,
    }
    response = api_client.post("/api/pretrain/jobs", data={"payload": json.dumps(payload)})
    assert response.status_code == 200
    assert "job_id" in response.json()


@pytest.mark.integration
def test_pretrain_job_with_multiple_training_text_paths(api_client: TestClient):
    """Test creating a pretrain job with multiple training_text_paths for concatenation."""
    payload = {
        "model_config": ModelConfig.gpt_small().to_dict(),
        "tokenizer_type": "character",
        "use_einops": True,
        "training": {
            "batch_size": 2,
            "epochs": 1,
            "max_steps_per_epoch": 2,
            "learning_rate": 1e-3,
            "weight_decay": 0.0,
            "eval_interval": 1,
            "eval_iters": 1,
            "save_interval": 10,
        },
        "training_text_paths": [
            "input_data/pretraining/orwell.txt",
            "input_data/pretraining/dickens.txt",
            "input_data/pretraining/shakespeare.txt",
        ],
        "auto_start": False,
    }
    response = api_client.post("/api/pretrain/jobs", data={"payload": json.dumps(payload)})
    assert response.status_code == 200
    assert "job_id" in response.json()


@pytest.mark.integration
def test_pretrain_job_with_file_upload(api_client: TestClient):
    """Test creating a pretrain job with an uploaded training file."""
    payload = {
        "model_config": ModelConfig.gpt_small().to_dict(),
        "tokenizer_type": "character",
        "use_einops": True,
        "training": {
            "batch_size": 2,
            "epochs": 1,
            "max_steps_per_epoch": 2,
            "learning_rate": 1e-3,
            "weight_decay": 0.0,
            "eval_interval": 1,
            "eval_iters": 1,
            "save_interval": 10,
        },
        "auto_start": False,
    }
    # Create a simple text file for upload
    file_content = b"This is custom training text from an uploaded file."
    files = {"training_file": ("custom.txt", file_content, "text/plain")}
    response = api_client.post(
        "/api/pretrain/jobs",
        data={"payload": json.dumps(payload)},
        files=files,
    )
    assert response.status_code == 200
    assert "job_id" in response.json()


@pytest.mark.integration
def test_pretrain_job_with_upload_and_paths_combined(api_client: TestClient):
    """Test creating a pretrain job with both uploaded file and training_text_paths."""
    payload = {
        "model_config": ModelConfig.gpt_small().to_dict(),
        "tokenizer_type": "character",
        "use_einops": True,
        "training": {
            "batch_size": 2,
            "epochs": 1,
            "max_steps_per_epoch": 2,
            "learning_rate": 1e-3,
            "weight_decay": 0.0,
            "eval_interval": 1,
            "eval_iters": 1,
            "save_interval": 10,
        },
        "training_text_paths": ["input_data/pretraining/orwell.txt"],
        "auto_start": False,
    }
    # Create uploaded file
    file_content = b"Additional custom content from uploaded file."
    files = {"training_file": ("custom.txt", file_content, "text/plain")}
    response = api_client.post(
        "/api/pretrain/jobs",
        data={"payload": json.dumps(payload)},
        files=files,
    )
    assert response.status_code == 200
    assert "job_id" in response.json()


@pytest.mark.integration
def test_pretrain_job_cancel_endpoint(api_client: TestClient):
    """Test the pretrain job cancel endpoint used by Stop/Reset button."""
    # First create a job
    payload = {
        "model_config": ModelConfig.gpt_small().to_dict(),
        "tokenizer_type": "character",
        "use_einops": True,
        "training": {
            "batch_size": 2,
            "epochs": 1,
            "max_steps_per_epoch": 2,
            "learning_rate": 1e-3,
            "weight_decay": 0.0,
            "eval_interval": 1,
            "eval_iters": 1,
            "save_interval": 10,
        },
        "training_text_paths": ["input_data/pretraining/orwell.txt"],
        "auto_start": False,
    }
    create_response = api_client.post("/api/pretrain/jobs", data={"payload": json.dumps(payload)})
    assert create_response.status_code == 200
    job_id = create_response.json()["job_id"]

    # Now cancel the job
    cancel_response = api_client.post(f"/api/pretrain/jobs/{job_id}/cancel")
    assert cancel_response.status_code == 200
    assert cancel_response.json()["status"] == "canceled"


@pytest.mark.integration
def test_checkpoint_endpoints(api_client: TestClient, monkeypatch: pytest.MonkeyPatch):
    import backend.app.routers.checkpoints as checkpoints

    monkeypatch.setattr(
        checkpoints,
        "list_checkpoints",
        lambda: [
            {
                "id": "checkpoints/dummy.pt",
                "path": "checkpoints/dummy.pt",
                "run_id": "run-1",
                "is_finetuned": False,
                "name": "dummy.pt",
                "iter": 1,
                "mtime": 0.0,
                "size_bytes": 10,
            }
        ],
    )

    response = api_client.get("/api/checkpoints")
    assert response.status_code == 200
    assert response.json()["checkpoints"]

    monkeypatch.setattr(checkpoints, "resolve_checkpoint_path", lambda _: Path("checkpoints/dummy.pt"))
    monkeypatch.setattr(
        checkpoints.torch,
        "load",
        lambda *_args, **_kwargs: {
            "cfg": ModelConfig.gpt_small().to_dict(),
            "tokenizer_type": "character",
            "iter_num": 1,
            "is_finetuned": False,
            "use_lora": False,
        },
    )
    response = api_client.get("/api/checkpoints/checkpoints/dummy.pt")
    assert response.status_code == 200
    assert response.json()["tokenizer_type"] == "character"


@pytest.mark.integration
def test_pretrain_job_flow(api_client: TestClient):
    payload = {
        "model_config": ModelConfig.gpt_small().to_dict(),
        "tokenizer_type": "character",
        "use_einops": True,
        "training": {
            "batch_size": 2,
            "epochs": 1,
            "max_steps_per_epoch": 2,
            "learning_rate": 1e-3,
            "weight_decay": 0.0,
            "eval_interval": 1,
            "eval_iters": 1,
            "save_interval": 10,
        },
        "auto_start": False,
    }
    response = api_client.post("/api/pretrain/jobs", data={"payload": json.dumps(payload)})
    assert response.status_code == 200
    job_id = response.json()["job_id"]

    step = api_client.post(f"/api/pretrain/jobs/{job_id}/step", json={"include_batch": False})
    assert step.status_code == 200
    assert "metrics" in step.json()

    inspect_resp = api_client.post(
        f"/api/pretrain/jobs/{job_id}/inspect",
        json={"sample_index": 0, "max_tokens": 4, "top_k": 3},
    )
    assert inspect_resp.status_code == 200
    assert inspect_resp.json()["ok"] is True

    attention_resp = api_client.post(
        f"/api/pretrain/jobs/{job_id}/attention",
        json={"sample_index": 0, "layer": 0, "head": 0, "max_tokens": 4},
    )
    assert attention_resp.status_code == 200


@pytest.mark.integration
def test_finetune_job_flow(api_client: TestClient):
    payload = {
        "checkpoint_id": "checkpoints/dummy.pt",
        "max_length": 64,
        "use_lora": False,
        "training": {
            "batch_size": 2,
            "epochs": 1,
            "max_steps_per_epoch": 2,
            "learning_rate": 1e-5,
            "weight_decay": 0.0,
            "eval_interval": 1,
            "eval_iters": 1,
            "save_interval": 10,
        },
        "auto_start": False,
        "mask_prompt": True,
    }
    response = api_client.post("/api/finetune/jobs", data={"payload": json.dumps(payload)})
    assert response.status_code == 200
    job_id = response.json()["job_id"]

    step = api_client.post(f"/api/finetune/jobs/{job_id}/step", json={"include_batch": False})
    assert step.status_code == 200
    assert "metrics" in step.json()

    inspect_resp = api_client.post(
        f"/api/finetune/jobs/{job_id}/inspect",
        json={"sample_index": 0, "max_tokens": 4},
    )
    assert inspect_resp.status_code == 200
    assert inspect_resp.json()["ok"] is True

    attention_resp = api_client.post(
        f"/api/finetune/jobs/{job_id}/attention",
        json={"sample_index": 0, "layer": 0, "head": 0, "max_tokens": 4},
    )
    assert attention_resp.status_code == 200


@pytest.mark.integration
def test_inference_session_flow(api_client: TestClient):
    response = api_client.post(
        "/api/inference/sessions",
        json={"checkpoint_id": "checkpoints/dummy.pt"},
    )
    assert response.status_code == 200
    session_id = response.json()["session_id"]

    response = api_client.post(
        f"/api/inference/sessions/{session_id}/generate",
        json={"prompt": "Hello", "max_new_tokens": 3},
    )
    assert response.status_code == 200
    assert response.json()["generated_text"] == "generated"

    stream_resp = api_client.post(
        f"/api/inference/sessions/{session_id}/generate/stream",
        json={"prompt": "Hello", "max_new_tokens": 3},
    )
    assert stream_resp.status_code == 200
    assert "event: token" in stream_resp.text

    diag_resp = api_client.post(
        f"/api/inference/sessions/{session_id}/diagnostics",
        json={"prompt": "Hello"},
    )
    assert diag_resp.status_code == 200
    diag_id = diag_resp.json()["diagnostic_id"]

    attention = api_client.get(
        f"/api/inference/diagnostics/{diag_id}/attention",
        params={"layer": 0, "head": 0},
    )
    assert attention.status_code == 200
    assert attention.json()["token_labels"]

    logit_lens = api_client.get(
        f"/api/inference/diagnostics/{diag_id}/logit-lens",
        params={"position": 0, "top_k": 3},
    )
    assert logit_lens.status_code == 200
    assert logit_lens.json()["layers"]

    norms = api_client.get(f"/api/inference/diagnostics/{diag_id}/layer-norms")
    assert norms.status_code == 200
    assert norms.json()["layers"]

    delete_resp = api_client.delete(f"/api/inference/sessions/{session_id}")
    assert delete_resp.status_code == 200


@pytest.mark.integration
def test_demo_mode_blocks_training_and_inference(api_client: TestClient, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DEMO_MODE", "true")

    payload = {
        "model_config": ModelConfig.gpt_small().to_dict(),
        "tokenizer_type": "character",
        "use_einops": True,
        "training": {
            "batch_size": 2,
            "epochs": 1,
            "max_steps_per_epoch": 2,
            "learning_rate": 1e-3,
            "weight_decay": 0.0,
            "eval_interval": 1,
            "eval_iters": 1,
            "save_interval": 10,
        },
        "auto_start": False,
    }
    response = api_client.post("/api/pretrain/jobs", data={"payload": json.dumps(payload)})
    assert response.status_code == 403
    assert response.json()["detail"] == "This endpoint is disabled in demo mode."

    finetune_payload = {
        "checkpoint_id": "checkpoints/dummy.pt",
        "max_length": 64,
        "use_lora": False,
        "training": {
            "batch_size": 2,
            "epochs": 1,
            "max_steps_per_epoch": 2,
            "learning_rate": 1e-5,
            "weight_decay": 0.0,
            "eval_interval": 1,
            "eval_iters": 1,
            "save_interval": 10,
        },
        "auto_start": False,
        "mask_prompt": True,
    }
    response = api_client.post("/api/finetune/jobs", data={"payload": json.dumps(finetune_payload)})
    assert response.status_code == 403

    response = api_client.post("/api/inference/sessions", json={"checkpoint_id": "checkpoints/dummy.pt"})
    assert response.status_code == 403

    assert api_client.get("/api/health").status_code == 200


@pytest.mark.integration
def test_demo_mode_allows_data_sources_endpoint(api_client: TestClient, monkeypatch: pytest.MonkeyPatch):
    """Test that /api/pretrain/data-sources endpoint works in demo mode.
    
    This endpoint is read-only and should not be blocked even when demo mode is enabled.
    It allows users to see available pretraining text corpora without being able to start training.
    """
    monkeypatch.setenv("DEMO_MODE", "true")

    # Data sources endpoint should still work in demo mode
    response = api_client.get("/api/pretrain/data-sources")
    assert response.status_code == 200
    
    data = response.json()
    assert "sources" in data
    # Should return at least some sources
    assert isinstance(data["sources"], list)


@pytest.mark.integration
def test_demo_mode_blocks_pretrain_job_operations(api_client: TestClient, monkeypatch: pytest.MonkeyPatch):
    """Test that all pretrain job-related endpoints are blocked in demo mode."""
    monkeypatch.setenv("DEMO_MODE", "true")
    
    # Create job should be blocked
    payload = {
        "model_config": {"d_model": 64, "n_heads": 2, "n_layers": 2, "n_ctx": 64, "d_head": 32, "d_mlp": 128, "vocab_size": 100},
        "tokenizer_type": "character",
        "use_einops": True,
        "training": {
            "batch_size": 2,
            "epochs": 1,
            "max_steps_per_epoch": 2,
            "learning_rate": 1e-3,
            "weight_decay": 0.0,
            "eval_interval": 1,
            "eval_iters": 1,
            "save_interval": 10,
        },
        "auto_start": False,
    }
    response = api_client.post("/api/pretrain/jobs", data={"payload": json.dumps(payload)})
    assert response.status_code == 403
    
    # Step should be blocked (using fake job_id since we can't create one)
    response = api_client.post("/api/pretrain/jobs/fake-job-id/step", json={"include_batch": False})
    assert response.status_code == 403
    
    # Inspect should be blocked
    response = api_client.post("/api/pretrain/jobs/fake-job-id/inspect", json={"sample_index": 0, "max_tokens": 4, "top_k": 3})
    assert response.status_code == 403
    
    # Attention should be blocked
    response = api_client.post("/api/pretrain/jobs/fake-job-id/attention", json={"sample_index": 0, "layer": 0, "head": 0, "max_tokens": 4})
    assert response.status_code == 403
    
    # Pause should be blocked
    response = api_client.post("/api/pretrain/jobs/fake-job-id/pause")
    assert response.status_code == 403
    
    # Resume should be blocked
    response = api_client.post("/api/pretrain/jobs/fake-job-id/resume")
    assert response.status_code == 403
    
    # Cancel should be blocked
    response = api_client.post("/api/pretrain/jobs/fake-job-id/cancel")
    assert response.status_code == 403
    
    # Events should be blocked
    response = api_client.get("/api/pretrain/jobs/fake-job-id/events")
    assert response.status_code == 403


@pytest.mark.integration
def test_data_source_content_endpoint(api_client: TestClient):
    """Test the GET /api/pretrain/data-sources/{name}/content endpoint."""
    # Test with a known data source
    response = api_client.get("/api/pretrain/data-sources/George%20Orwell%20Collection/content")
    assert response.status_code == 200
    
    data = response.json()
    assert "name" in data
    assert "content" in data
    assert data["name"] == "George Orwell Collection"
    assert len(data["content"]) > 0


@pytest.mark.integration
def test_data_source_content_endpoint_not_found(api_client: TestClient):
    """Test the content endpoint returns 404 for unknown data sources."""
    response = api_client.get("/api/pretrain/data-sources/Unknown%20Source/content")
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


@pytest.mark.integration
def test_data_source_content_works_in_demo_mode(api_client: TestClient, monkeypatch: pytest.MonkeyPatch):
    """Test that data source content endpoint works in demo mode (read-only)."""
    monkeypatch.setenv("DEMO_MODE", "true")
    
    response = api_client.get("/api/pretrain/data-sources/George%20Orwell%20Collection/content")
    assert response.status_code == 200
    
    data = response.json()
    assert "content" in data


# --- Live samples and parameter counts, against the real model pipeline ---

SAMPLE_TEXT = (
    "It was a bright cold day in April, and the clocks were striking thirteen. "
    "Winston Smith, his chin nuzzled into his breast in an effort to escape the vile wind, "
    "slipped quickly through the glass doors of Victory Mansions. "
) * 40


@pytest.fixture
def real_pretrain_client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """A client whose pre-training jobs build and train a real (tiny) model."""
    from backend.app.core.jobs import JobRegistry
    from backend.app.main import app
    import backend.app.routers.pretrain as pretrain

    from backend.app.core import state
    from backend.app.core.active import ActiveJobs

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pretrain, "job_registry", JobRegistry())
    monkeypatch.setattr(state, "active_jobs", ActiveJobs())
    monkeypatch.setattr(pretrain, "get_device", lambda: torch.device("cpu"))
    client = TestClient(app)
    yield client
    # Stop whatever a test left running, so its thread doesn't outlive the test.
    state.active_jobs.stop()


def _tiny_config() -> dict:
    return ModelConfig(d_model=32, n_heads=2, d_head=16, d_mlp=64, n_layers=1, n_ctx=32).to_dict()


def _read_sse(client: TestClient, path: str) -> list[tuple[str, dict]]:
    events = []
    with client.stream("GET", path) as response:
        event = None
        for line in response.iter_lines():
            if line.startswith("event: "):
                event = line[len("event: "):]
            elif line.startswith("data: ") and event:
                events.append((event, json.loads(line[len("data: "):])))
                event = None
    return events


def test_pretrain_job_sends_sample_events(real_pretrain_client: TestClient):
    """A baseline sample at step 0, one every interval, and one on demand."""
    payload = {
        "model_config": _tiny_config(),
        "tokenizer_type": "character",
        "training": {"batch_size": 2, "epochs": 1, "max_steps_per_epoch": 50,
                     "eval_interval": 0, "save_interval": 0},
        "auto_start": False,
        # "Q" and "~" never appear in the training text, so a character
        # tokenizer must leave them out rather than crash.
        "sampling": {"prompt": "Q~It was a cold", "interval": 2, "max_new_tokens": 12},
    }
    response = real_pretrain_client.post(
        "/api/pretrain/jobs",
        data={"payload": json.dumps(payload)},
        files={"training_file": ("text.txt", SAMPLE_TEXT, "text/plain")},
    )
    assert response.status_code == 200
    job_id = response.json()["job_id"]
    base = f"/api/pretrain/jobs/{job_id}"

    for _ in range(4):
        assert real_pretrain_client.post(f"{base}/step", json={}).status_code == 200
    on_demand = real_pretrain_client.post(f"{base}/sample")
    assert on_demand.status_code == 200
    assert on_demand.json()["on_demand"] is True
    assert on_demand.json()["iter"] == 4

    import backend.app.routers.pretrain as pretrain

    assert pretrain.job_registry.get(job_id).trainer.model.training  # left in training mode

    samples = real_pretrain_client.get(f"{base}/snapshot").json()["samples"]

    # Step 0 before training, then every 2 steps, then the on-demand one.
    assert [s["iter"] for s in samples] == [0, 2, 4, 4]
    assert [s["on_demand"] for s in samples] == [False, False, False, True]
    for sample in samples:
        assert sample["prompt"] == "It was a cold"
        assert sample["dropped_characters"] == ["Q", "~"]
        assert isinstance(sample["text"], str) and sample["text"]
        assert sample["elapsed_time"] >= 0


def test_sample_now_needs_sampling_enabled(real_pretrain_client: TestClient):
    payload = {
        "model_config": _tiny_config(),
        "tokenizer_type": "character",
        "training": {"batch_size": 2, "epochs": 1, "max_steps_per_epoch": 5,
                     "eval_interval": 0, "save_interval": 0},
        "auto_start": False,
    }
    response = real_pretrain_client.post(
        "/api/pretrain/jobs",
        data={"payload": json.dumps(payload)},
        files={"training_file": ("text.txt", SAMPLE_TEXT, "text/plain")},
    )
    job_id = response.json()["job_id"]
    assert real_pretrain_client.post(f"/api/pretrain/jobs/{job_id}/sample").status_code == 400
    real_pretrain_client.post(f"/api/pretrain/jobs/{job_id}/cancel")


@pytest.mark.parametrize(
    "preset, tokenizer_type, moe",
    [
        ("gpt_small", "character", False),
        ("gpt_small", "bpe-tiktoken", False),
        ("llama_small", "character", False),
        ("llama_small", "character", True),
    ],
)
def test_param_count_matches_real_model(
    real_pretrain_client: TestClient, preset: str, tokenizer_type: str, moe: bool
):
    """The Pre-Training page's figure equals sum(p.numel()) of the model a job builds."""
    from pretraining.data.dataset import TransformerDataset
    from pretraining.model.model import TransformerModel

    cfg = getattr(ModelConfig, preset)()
    if moe:
        cfg.use_moe, cfg.num_experts, cfg.num_experts_per_tok = True, 4, 2
    payload = {"model_config": cfg.to_dict(), "tokenizer_type": tokenizer_type, "use_einops": True}
    response = real_pretrain_client.post(
        "/api/pretrain/param-count",
        data={"payload": json.dumps(payload)},
        files={"training_file": ("text.txt", SAMPLE_TEXT, "text/plain")},
    )
    assert response.status_code == 200
    counted = response.json()

    dataset = TransformerDataset(SAMPLE_TEXT, ModelConfig.from_dict(cfg.to_dict()), tokenizer_type=tokenizer_type)
    model = TransformerModel(dataset.cfg, use_einops=True)
    assert counted["total"] == sum(p.numel() for p in model.parameters())
    assert counted["d_vocab"] == dataset.tokenizer.vocab_size
    token_tables = model.embed.W_E.numel() + sum(p.numel() for p in model.unembed.parameters())
    assert counted["token_tables"] == token_tables


def test_param_count_works_in_demo_mode(real_pretrain_client: TestClient, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DEMO_MODE", "true")
    payload = {"model_config": ModelConfig.gpt_small().to_dict(), "tokenizer_type": "bpe-tiktoken"}
    response = real_pretrain_client.post(
        "/api/pretrain/param-count",
        data={"payload": json.dumps(payload)},
        files={"training_file": ("text.txt", SAMPLE_TEXT, "text/plain")},
    )
    assert response.status_code == 200
    assert response.json()["total"] == 28_952_576  # GPT-2 small with the GPT-2 vocabulary


# --- One job at a time, reattaching, and stopping ---


def _start_tiny_pretrain(client: TestClient, **overrides) -> str:
    payload = {
        "model_config": _tiny_config(),
        "tokenizer_type": "character",
        "training": {"batch_size": 2, "epochs": 1, "max_steps_per_epoch": 6,
                     "eval_interval": 2, "eval_iters": 1, "save_interval": 0},
        "auto_start": False,
        "sampling": {"prompt": "It was a cold", "interval": 3, "max_new_tokens": 8},
    }
    payload.update(overrides)
    response = client.post(
        "/api/pretrain/jobs",
        data={"payload": json.dumps(payload)},
        files={"training_file": ("text.txt", SAMPLE_TEXT, "text/plain")},
    )
    assert response.status_code == 200, response.text
    return response.json()["job_id"]


def test_second_start_is_refused_with_409(api_client: TestClient):
    """While one job is running or paused, no other job of any kind may start."""
    payload = {"model_config": ModelConfig.gpt_small().to_dict(), "tokenizer_type": "character",
               "auto_start": False}
    first = api_client.post("/api/pretrain/jobs", data={"payload": json.dumps(payload)})
    assert first.status_code == 200
    first_id = first.json()["job_id"]

    second = api_client.post("/api/pretrain/jobs", data={"payload": json.dumps(payload)})
    assert second.status_code == 409
    detail = second.json()["detail"]
    assert detail["active_job"]["job_id"] == first_id
    assert detail["active_job"]["kind"] == "pretrain"
    assert detail["active_job"]["iter"] == 0
    assert "created_at" in detail["active_job"]
    assert "pre-training" in detail["message"] and "step 0" in detail["message"]

    # A different kind of job is refused too.
    sft = api_client.post(
        "/api/finetune/jobs",
        data={"payload": json.dumps({"checkpoint_id": "checkpoints/dummy.pt", "auto_start": False})},
    )
    assert sft.status_code == 409

    active = api_client.get("/api/jobs/active").json()["job"]
    assert active["job_id"] == first_id and active["page"] == "/pretrain"

    # Once stopped, a new job may start.
    assert api_client.post("/api/jobs/stop", json={"job_id": first_id}).json()["stopped"]["job_id"] == first_id
    assert api_client.get("/api/jobs/active").json()["job"] is None
    assert api_client.post("/api/pretrain/jobs", data={"payload": json.dumps(payload)}).status_code == 200


def test_reattach_returns_full_history(real_pretrain_client: TestClient):
    """A page that reloads gets every sample and evaluation so far, not only new events."""
    job_id = _start_tiny_pretrain(real_pretrain_client, auto_start=True)
    for _ in range(200):
        if real_pretrain_client.get(f"/api/pretrain/jobs/{job_id}").json()["status"] == "completed":
            break
        time.sleep(0.05)

    # The finished run is still the current job, so a reloaded page finds it.
    current = real_pretrain_client.get("/api/jobs/current").json()["job"]
    assert current["job_id"] == job_id and current["status"] == "completed"
    assert current["active"] is False
    assert current["final_checkpoint"].endswith("final_model.pt")
    assert real_pretrain_client.get("/api/jobs/active").json()["job"] is None

    # The event stream starts with everything so far.
    events = _read_sse(real_pretrain_client, f"/api/pretrain/jobs/{job_id}/events")
    assert events[0][0] == "snapshot"
    snapshot = events[0][1]
    assert [s["iter"] for s in snapshot["samples"]] == [0, 3, 6]
    assert [e["iter"] for e in snapshot["evals"]] == [2, 4, 6]
    assert [p["iter"] for p in snapshot["metrics"]] == [1, 2, 3, 4, 5, 6]
    assert snapshot["settings"]["sampling"]["prompt"] == "It was a cold"
    assert snapshot["settings"]["tokenizer_type"] == "character"
    assert snapshot["job"]["status"] == "completed"
    assert events[-1][0] == "done"

    # The same history is available without a stream.
    assert real_pretrain_client.get(f"/api/pretrain/jobs/{job_id}/snapshot").json()["samples"] == snapshot["samples"]


def test_stop_ends_the_job_and_frees_the_model(real_pretrain_client: TestClient):
    import gc
    import weakref

    import backend.app.routers.pretrain as pretrain

    job_id = _start_tiny_pretrain(
        real_pretrain_client,
        auto_start=True,
        training={"batch_size": 2, "epochs": 1, "max_steps_per_epoch": 100000,
                  "eval_interval": 0, "save_interval": 0},
    )
    job = pretrain.job_registry.get(job_id)
    for _ in range(200):
        if job.step > 2:
            break
        time.sleep(0.02)
    assert job.thread_alive
    model_ref = weakref.ref(job.trainer.model)

    stopped = real_pretrain_client.post("/api/jobs/stop", json={}).json()["stopped"]
    assert stopped["job_id"] == job_id and stopped["status"] == "canceled"

    assert not job.thread_alive  # the training thread has ended
    step_after_stop = job.step
    time.sleep(0.2)
    assert job.step == step_after_stop  # and it is not still training
    assert job.trainer is None
    gc.collect()
    assert model_ref() is None  # the model has been freed
    assert real_pretrain_client.get(f"/api/pretrain/jobs/{job_id}").status_code == 404
    assert real_pretrain_client.get("/api/jobs/current").json()["job"] is None


def test_arithmetic_sft_refuses_a_tokenizer_that_cannot_write_the_prompt(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    """Clear message instead of a bare KeyError from the dataset."""
    import backend.app.routers.finetune as finetune
    from pretraining.tokenization.tokenizer import CharacterTokenizer

    monkeypatch.setattr(
        finetune, "load_tokenizer_for_checkpoint", lambda *_: CharacterTokenizer("plain text, no sums")
    )
    response = api_client.post(
        "/api/finetune/jobs",
        data={"payload": json.dumps(
            {"checkpoint_id": "checkpoints/dummy.pt", "dataset": "arithmetic", "max_length": 32}
        )},
    )
    assert response.status_code == 400
    assert "Symbols for sums" in response.json()["detail"]
    assert "'+'" in response.json()["detail"]
