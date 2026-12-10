"use client";

/**
 * The status badge (RUNNING, PAUSED, COMPLETED...), the "n / total" counter
 * and the bar that fills beneath them. Training controls on every page use
 * it, and so does the RL page's held-out check.
 */
export default function ProgressStatus({
  status,
  done,
  total,
  fraction,
}: {
  status: string;
  done: number;
  total: number | null | undefined;
  // How full the bar is, 0 to 1. Defaults to done / total.
  fraction?: number;
}) {
  const filled = fraction ?? (total ? Math.min(done / total, 1) : 0);
  return (
    <>
      <div className="flex-between" style={{ marginBottom: 8 }}>
        <span className="badge">{status}</span>
        <span className="badge">
          {done} / {total}
        </span>
      </div>
      <div
        className="progress"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={total ?? undefined}
        aria-valuenow={done}
      >
        <span style={{ width: `${filled * 100}%` }} />
      </div>
    </>
  );
}
