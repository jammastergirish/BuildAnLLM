"use client";

import { ReactNode, useEffect, useState } from "react";
import { formatSampleLabel } from "../lib/time";

// A completion written by the live model while it trains (a "sample" event).
export type SamplePayload = {
  iter: number;
  elapsed_time: number;
  on_demand: boolean;
  prompt: string;
  text: string;
  dropped_characters?: string[];
  error?: string;
  // Arithmetic fine-tuning only: whether this answer is right, and how many
  // of a fixed set of unseen problems the model answered at this step.
  answer?: { target: number; format_ok: boolean; correct: boolean };
  // The model's likeliest answer to the same question: what the score counts.
  likeliest?: { text: string; format_ok: boolean; correct: boolean };
  // One score per size of number: 2-digit sums (as in the RL demo) and 3-digit.
  scores?: { digits: number; format: number; correct: number; total: number }[];
};

const REPLAY_STEP_MS = 1500;

/**
 * One sample at a time, with a slider to move back and forth through training.
 *
 * While "live", the newest sample is shown and new ones replace it as they
 * arrive. Moving the slider back freezes the view on that moment until you
 * return to the end or press Live. Replay plays every sample from the first,
 * so an audience can watch the writing improve in a few seconds.
 *
 * `samples` must be in the order they were written, oldest first.
 */
export default function SampleTimeline({
  samples,
  renderExtras,
}: {
  samples: SamplePayload[];
  // Something to show with every sample, such as a score.
  renderExtras?: (sample: SamplePayload) => ReactNode;
}) {
  // null means "follow the newest sample".
  const [pinned, setPinned] = useState<number | null>(null);
  const [replaying, setReplaying] = useState(false);

  const last = samples.length - 1;
  const index = pinned === null ? last : Math.min(pinned, last);
  const isLive = pinned === null;

  // A cleared list (a new or reset job) starts live again.
  useEffect(() => {
    if (samples.length === 0) {
      setPinned(null);
      setReplaying(false);
    }
  }, [samples.length]);

  useEffect(() => {
    if (!replaying) return;
    const timer = setTimeout(() => {
      // Reaching the newest sample ends the replay and goes back to live.
      if (index + 1 >= last) {
        setReplaying(false);
        setPinned(null);
      } else {
        setPinned(index + 1);
      }
    }, REPLAY_STEP_MS);
    return () => clearTimeout(timer);
  }, [replaying, index, last]);

  if (samples.length === 0) {
    return null;
  }

  const show = (next: number) => {
    setReplaying(false);
    const clamped = Math.max(0, Math.min(last, next));
    setPinned(clamped === last ? null : clamped);
  };

  const replay = () => {
    setPinned(0);
    setReplaying(true);
  };

  const current = samples[index];

  return (
    <div
      style={{
        padding: "20px 24px",
        borderRadius: 14,
        background: "var(--bg-1)",
        border: "2px solid var(--accent)",
      }}
    >
      <div
        className="flex-between"
        style={{ gap: 12, marginBottom: 12, flexWrap: "wrap" }}
      >
        <div
          style={{
            fontSize: "1.4rem",
            fontWeight: 700,
            color: "var(--accent)",
          }}
        >
          {formatSampleLabel(current.iter, current.elapsed_time)}
          {current.on_demand ? " · on demand" : ""}
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <span
            style={{
              color: "var(--ink-2)",
              fontVariantNumeric: "tabular-nums",
            }}
          >
            {index + 1} of {samples.length}
          </span>
          <button
            type="button"
            className={isLive ? "primary" : "secondary"}
            aria-pressed={isLive}
            onClick={() => show(last)}
            title="Show each new sample as it arrives"
          >
            {isLive ? "● Live" : "Go live"}
          </button>
        </div>
      </div>

      {/*
        Every sample sits in the same grid cell and only the current one is
        visible, so the box is always as tall as the longest sample and the
        slider doesn't jump about as you move through time.
      */}
      <div style={{ display: "grid" }}>
        {samples.map((sample, i) => (
          <div
            key={i}
            aria-hidden={i !== index}
            style={{
              gridArea: "1 / 1",
              visibility: i === index ? "visible" : "hidden",
            }}
          >
            {renderExtras?.(sample)}
            {sample.error ? (
              <p style={{ fontSize: "1.25rem", margin: 0 }}>{sample.error}</p>
            ) : (
              <p
                style={{
                  fontSize: "1.6rem",
                  lineHeight: 1.5,
                  margin: 0,
                  whiteSpace: "pre-wrap",
                  wordBreak: "break-word",
                  fontFamily: "Georgia, 'Times New Roman', serif",
                }}
              >
                <span style={{ color: "var(--ink-2)" }}>{sample.prompt}</span>
                <span style={{ color: "var(--ink-1)" }}>{sample.text}</span>
              </p>
            )}
            {sample.dropped_characters &&
              sample.dropped_characters.length > 0 && (
                <p style={{ color: "var(--ink-2)", margin: "8px 0 0" }}>
                  Left out of the prompt, because the training text never uses
                  them:{" "}
                  {sample.dropped_characters
                    .map((c) => JSON.stringify(c))
                    .join(" ")}
                </p>
              )}
          </div>
        ))}
      </div>

      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: 12,
          marginTop: 20,
        }}
      >
        <button
          type="button"
          className="secondary"
          onClick={() => show(index - 1)}
          disabled={index === 0}
          aria-label="Earlier sample"
        >
          ◀
        </button>
        <input
          type="range"
          min={0}
          max={last}
          step={1}
          value={index}
          onChange={(event) => show(Number(event.target.value))}
          aria-label="Move through training"
          aria-valuetext={formatSampleLabel(current.iter, current.elapsed_time)}
          style={{ flex: 1 }}
        />
        <button
          type="button"
          className="secondary"
          onClick={() => show(index + 1)}
          disabled={index === last}
          aria-label="Later sample"
        >
          ▶
        </button>
        <button
          type="button"
          className="secondary"
          onClick={replaying ? () => show(index) : replay}
          disabled={samples.length < 2}
        >
          {replaying ? "Stop" : "Replay"}
        </button>
      </div>
      <div
        className="flex-between"
        style={{ color: "var(--ink-2)", marginTop: 6, fontSize: "0.9rem" }}
      >
        <span>step {samples[0].iter.toLocaleString("en-US")}</span>
        <span>step {samples[last].iter.toLocaleString("en-US")}</span>
      </div>
    </div>
  );
}
