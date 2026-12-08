import { fetchJson } from "./api";

export type JobKind = "pretrain" | "finetune" | "rl";

/** The one training job, as /api/jobs/current and /api/jobs/active describe it. */
export type CurrentJob = {
  job_id: string;
  kind: JobKind;
  status: string;
  iter: number;
  max_iters: number | null;
  created_at: number;
  elapsed_time?: number;
  iter_per_sec?: number | null;
  eta_seconds?: number | null;
  error?: string | null;
  output_dir?: string | null;
  final_checkpoint?: string | null;
  active: boolean;
  page: string;
};

export const JOB_KIND_LABELS: Record<JobKind, string> = {
  pretrain: "Pre-training",
  finetune: "Supervised fine-tuning",
  rl: "Reinforcement learning",
};

export async function fetchCurrentJob(): Promise<CurrentJob | null> {
  const data = await fetchJson<{ job: CurrentJob | null }>("/api/jobs/current");
  return data.job;
}

export async function fetchActiveJob(): Promise<CurrentJob | null> {
  const data = await fetchJson<{ job: CurrentJob | null }>("/api/jobs/active");
  return data.job;
}

/** End the job's training thread and free its model on the server. */
export async function stopJob(jobId?: string): Promise<void> {
  await fetchJson("/api/jobs/stop", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ job_id: jobId ?? null }),
  });
}

/** "Training: step 9,000 of 30,000", or for RL "Reinforcement learning: 25 updates". */
export function describeJobProgress(job: CurrentJob): string {
  const step = job.iter.toLocaleString("en-US");
  if (job.kind === "rl") {
    return `Reinforcement learning: ${step} update${job.iter === 1 ? "" : "s"}`;
  }
  const total = job.max_iters ? ` of ${job.max_iters.toLocaleString("en-US")}` : "";
  const paused = job.status === "paused" ? " (paused)" : "";
  return `Training: step ${step}${total}${paused}`;
}

/**
 * The readable message from a failed request. A refused start (HTTP 409)
 * carries {detail: {message, active_job}}; other errors carry {detail: "..."}.
 */
export function readApiError(err: unknown): string {
  const message = (err as Error)?.message ?? String(err);
  try {
    const parsed = JSON.parse(message);
    const detail = parsed?.detail;
    if (typeof detail === "string") return detail;
    if (detail?.message) return detail.message;
  } catch {
    // not JSON: use the text as it is
  }
  return message;
}

/**
 * Keep a growing curve under `max` points by dropping every other point
 * (always keeping the first), mirroring how the server thins its history.
 */
export function appendThinned<T>(points: T[], point: T, max = 2000): T[] {
  const next = [...points, point];
  if (next.length <= max) return next;
  return [next[0], ...next.slice(1).filter((_, i) => i % 2 === 1)];
}
