"use client";

import { ReactNode, useState } from "react";
import { fetchJson } from "../lib/api";
import { readApiError } from "../lib/jobs";
import SampleTimeline, { SamplePayload } from "./SampleTimeline";

export type SampleSettings = {
  prompt: string;
  interval: number;
  max_new_tokens: number;
};

const FINISHED = ["completed", "error", "canceled"];

/**
 * The Samples card on the Pre-Training and Supervised Fine-Tuning pages: what
 * to sample and how often, a "Sample now" button, and the timeline of what the
 * model wrote. Both pages' jobs write samples through the same backend hook
 * (TrainingJob in backend/app/core/jobs.py); only the job kind in the URL differs.
 *
 * `renderExtras` adds something to every sample, such as the fine-tuning
 * page's arithmetic score and right/wrong mark.
 */
export default function SamplesPanel({
  jobKind,
  job,
  samples,
  settings,
  onSettingsChange,
  disabled = false,
  promptPlaceholder,
  note,
  renderExtras,
  onError,
}: {
  jobKind: "pretrain" | "finetune";
  job: { job_id: string; status: string } | null;
  samples: SamplePayload[];
  settings: SampleSettings;
  onSettingsChange: (settings: SampleSettings) => void;
  disabled?: boolean;
  promptPlaceholder?: string;
  note?: ReactNode;
  renderExtras?: (sample: SamplePayload) => ReactNode;
  onError: (message: string | null) => void;
}) {
  const [isSampling, setIsSampling] = useState(false);
  const isInactive = !job || FINISHED.includes(job.status);
  const update = (change: Partial<SampleSettings>) =>
    onSettingsChange({ ...settings, ...change });

  const sampleNow = async () => {
    if (!job) return;
    setIsSampling(true);
    onError(null);
    try {
      // The sample also arrives as an event, which adds it to the list.
      await fetchJson(`/api/${jobKind}/jobs/${job.job_id}/sample`, {
        method: "POST",
      });
    } catch (err) {
      onError(readApiError(err));
    } finally {
      setIsSampling(false);
    }
  };

  return (
    <div className="card">
      <div className="grid-3">
        <div style={{ gridColumn: "span 3" }}>
          <label htmlFor="sample-prompt">Prompt</label>
          <input
            id="sample-prompt"
            type="text"
            value={settings.prompt}
            placeholder={promptPlaceholder}
            disabled={Boolean(job)}
            onChange={(event) => update({ prompt: event.target.value })}
          />
        </div>
        <div>
          <label htmlFor="sample-interval">Sample every (steps)</label>
          <input
            id="sample-interval"
            type="number"
            min={0}
            value={settings.interval}
            disabled={Boolean(job)}
            onChange={(event) =>
              update({ interval: Number(event.target.value) })
            }
          />
        </div>
        <div>
          <label htmlFor="sample-max-tokens">Max new tokens</label>
          <input
            id="sample-max-tokens"
            type="number"
            min={1}
            max={500}
            value={settings.max_new_tokens}
            disabled={Boolean(job)}
            onChange={(event) =>
              update({ max_new_tokens: Number(event.target.value) })
            }
          />
        </div>
        <div style={{ display: "flex", alignItems: "flex-end" }}>
          <button
            type="button"
            className="secondary"
            onClick={sampleNow}
            disabled={
              disabled ||
              !job ||
              isInactive ||
              isSampling ||
              settings.interval <= 0
            }
          >
            {isSampling ? "Writing..." : "Sample now"}
          </button>
        </div>
      </div>
      <p style={{ color: "var(--ink-2)", marginBottom: 0 }}>
        The model completes the prompt once before training starts, then every{" "}
        {settings.interval.toLocaleString("en-US")} steps. Every sample uses the
        same prompt, temperature and random seed, so any change between samples
        comes from training. Set the interval to 0 to turn samples off. These
        settings are fixed once training starts.
      </p>
      {note}

      <div style={{ marginTop: 20 }}>
        {samples.length === 0 ? (
          <p style={{ fontSize: "1.25rem", color: "var(--ink-2)", margin: 0 }}>
            {job
              ? "Waiting for the first sample..."
              : "Start training to see the model write."}
          </p>
        ) : (
          <SampleTimeline samples={samples} renderExtras={renderExtras} />
        )}
      </div>
    </div>
  );
}
