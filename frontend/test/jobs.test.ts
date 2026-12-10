import { appendThinned, describeJobProgress, readApiError, type CurrentJob } from "../lib/jobs";

const job = (over: Partial<CurrentJob>): CurrentJob => ({
  job_id: "j",
  kind: "pretrain",
  status: "running",
  iter: 9000,
  max_iters: 30000,
  created_at: 0,
  active: true,
  page: "/pretrain",
  ...over,
});

describe("job helpers", () => {
  it("describes progress for the header", () => {
    expect(describeJobProgress(job({}))).toBe("Training: step 9,000 of 30,000");
    expect(describeJobProgress(job({ status: "paused" }))).toBe("Training: step 9,000 of 30,000 (paused)");
    expect(describeJobProgress(job({ kind: "rl", iter: 25, max_iters: 300 }))).toBe(
      "Reinforcement learning: update 25 of 300"
    );
  });

  it("reads the message from a refused start", () => {
    const refused = new Error(
      JSON.stringify({ detail: { message: "A pre-training job is already running.", active_job: {} } })
    );
    expect(readApiError(refused)).toBe("A pre-training job is already running.");
    expect(readApiError(new Error(JSON.stringify({ detail: "Job not found" })))).toBe("Job not found");
    expect(readApiError(new Error("Network down"))).toBe("Network down");
  });

  it("keeps a growing curve short, always keeping the first point", () => {
    let points: number[] = [];
    for (let i = 1; i <= 10_000; i += 1) points = appendThinned(points, i, 100);
    expect(points.length).toBeLessThanOrEqual(100);
    expect(points[0]).toBe(1);
    expect(points[points.length - 1]).toBeGreaterThan(9_000);
  });
});
