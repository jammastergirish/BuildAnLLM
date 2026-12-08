"""Shared in-memory state for jobs and sessions."""

from backend.app.core.active import ActiveJobs
from backend.app.core.jobs import InferenceRegistry, JobRegistry

job_registry = JobRegistry()
inference_registry = InferenceRegistry()
# Same registry shape, keyed by session_id; holds RL (GRPO) sessions.
rl_registry = InferenceRegistry()
# At most one training job (pre-training, SFT or RL) at a time.
active_jobs = ActiveJobs()
