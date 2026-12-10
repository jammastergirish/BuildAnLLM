"use client";

import { JobStatus } from "../lib/api";
import ProgressStatus from "./ProgressStatus";

type TrainingControlsProps = {
  job: JobStatus | null;
  isRunning: boolean;
  isPaused: boolean;
  isCreating?: boolean;
  disabled?: boolean;
  disabledReason?: string;
  progress: number;
  startLabel: string;
  error?: string | null;
  onPrimary: () => void;
  onStep: () => void;
  onReset?: () => void;
  // Replace the primary button's usual label, e.g. "Start" for a loaded RL model.
  primaryLabel?: string;
  resetLabel?: string;
};

export default function TrainingControls({
  job,
  isRunning,
  isPaused,
  isCreating = false,
  disabled = false,
  disabledReason,
  progress,
  startLabel,
  error,
  onPrimary,
  onStep,
  onReset,
  primaryLabel: primaryLabelOverride,
  resetLabel = "Stop / Reset",
}: TrainingControlsProps) {
  const primaryLabel = isCreating
    ? "Initializing..."
    : primaryLabelOverride
    ? primaryLabelOverride
    : !job
    ? startLabel
    : isRunning
    ? "Pause"
    : isPaused
    ? "Resume"
    : "Start New";

  const primaryDisabled = isCreating || disabled;
  const stepDisabled = disabled || !job || isRunning;
  const resetDisabled = disabled || !job;

  return (
    <div className="card">
      <div className="inline-row" style={{ marginBottom: 12 }}>
        <button className="primary" onClick={onPrimary} disabled={primaryDisabled}>
          {primaryLabel}
        </button>
        <button className="secondary" onClick={onStep} disabled={stepDisabled}>
          Step
        </button>
        {onReset && (
          <button
            className="secondary"
            onClick={onReset}
            disabled={resetDisabled}
            style={{ marginLeft: "auto" }}
            title="Stop training and reset all state"
          >
            {resetLabel}
          </button>
        )}
      </div>

      {disabled && disabledReason && <p className="badge demo-badge">{disabledReason}</p>}
      {job && <ProgressStatus status={job.status} done={job.iter} total={job.max_iters} fraction={progress} />}

      {error && <p style={{ color: "#b42318" }}>{error}</p>}
    </div>
  );
}
