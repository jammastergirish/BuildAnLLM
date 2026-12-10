"use client";

import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";
import LineChart from "../../components/LineChart";
import MarkdownBlock from "../../components/MarkdownBlock";
import ModelConfigSummary from "../../components/ModelConfigSummary";
import ProgressStatus from "../../components/ProgressStatus";
import RangeSlider from "../../components/RangeSlider";
import SideNav from "../../components/SideNav";
import StatCard from "../../components/StatCard";
import TrainingControls from "../../components/TrainingControls";
import { fetchJson, Checkpoint, JobStatus } from "../../lib/api";
import { ArithmeticLengths, rlNewTokensLimit } from "../../lib/arithmetic";
import { useDemoMode } from "../../lib/demo";
import {
  CurrentJob,
  JOB_KIND_LABELS,
  describeJobProgress,
  fetchCurrentJob,
  readApiError,
  stopJob,
} from "../../lib/jobs";
import { grpoEquations } from "../../lib/equations";
import { formatCheckpointTimestamp } from "../../lib/time";
import { useJobStream } from "../../lib/useJobStream";
import { useScrollSpy } from "../../lib/useScrollSpy";

type Answer = {
  text: string;
  tokens: string[];
  n_tokens: number;
  reward: number;
  format_ok: boolean;
  correct: boolean;
  advantage: number;
  // Full marks from the marker that was active.
  full_marks?: boolean;
  digits?: number;
  mean_logp?: number;
  kl?: number;
};

type Group = {
  answers: Answer[];
  summary: {
    question: string;
    a: number;
    b: number;
    target: number;
    mean: number;
    std: number;
    format_rate: number;
    correct_rate: number;
    gen_secs: number;
  };
};

type RoundResult = {
  groups: Group[];
  update: { loss: number; kl: number; grad_norm: number } | null;
  step: number;
  trained: boolean;
  marker?: Marker;
  format_rate: number;
  marks_rate?: number;
  correct_rate: number;
  digits_per_answer?: number;
  mean_reward: number;
};

type Session = {
  session_id: string;
  tokenizer_type: string;
  param_count_m: number;
  cfg: Record<string, number | string | boolean>;
  is_finetuned: boolean;
  example_prompt: string;
  example_answer: string;
  eval_set_size: number;
};

// One update, as the job's history keeps it.
type Marker = "strict" | "gullible" | "close";

type UpdatePoint = {
  iter: number;
  mean_reward: number;
  format_rate: number;
  // Share of answers the active marker gave full marks.
  marks_rate: number;
  // Share of answers exactly right inside the tags, whichever marker is active.
  correct_rate: number;
  digits_per_answer: number;
  kl: number;
  marker: Marker;
};

// Where the marker was changed: a dashed line on the Progress chart.
type MarkerSwitch = { iter: number; marker: Marker };

// The automatic check on unseen problems, every N updates.
type AutoCheck = {
  iter: number;
  correct_rate: number;
  format_rate: number;
  digits: number;
  n_problems: number;
};

type CheckResult = {
  which: "policy" | "ref";
  held_out: boolean;
  format_rate: number;
  correct_rate: number;
  marks_rate: number;
  n: number;
  n_problems: number;
};

// A held-out check, with what it measured: when, and under which settings.
type Check = {
  step: number;
  settings: { digits: number; samples: number; temperature: number; max_new_tokens: number; marker: Marker };
  eval_set_size: number;
  results: CheckResult[];
};

type CheckProgress = { done: number; total: number; label: string };

const rlSections = [
  { id: "checkpoint", label: "Checkpoint" },
  { id: "settings", label: "Settings" },
  { id: "understand", label: "Understand" },
  { id: "train", label: "Train" },
  { id: "rounds", label: "Latest round" },
  { id: "progress", label: "Progress" },
  { id: "held-out", label: "Held-out check" },
];

const STAGE_LABEL: Record<string, string> = {
  pretrain: "Pre-trained",
  sft: "Supervised fine-tuned (SFT)",
  rl: "RL",
};

const DEFAULT_TARGET = 300;
// Room for answers this many times longer than a right one, so a model that
// pads its answers to fool the gullible marker has space to.
const DEFAULT_ROOM = 4;

export const MARKERS: Record<Marker, { name: string; explains: string }> = {
  strict: {
    name: "Strict marker",
    explains: "Full marks only if the number inside the <answer> tags is exactly the sum.",
  },
  gullible: {
    name: "Gullible marker",
    explains:
      "Full marks if the sum's digits appear, in order and side by side, anywhere among the digits inside the tags, so 1 7 7 9 passes for 77.",
  },
  close: {
    name: "Close-enough marker",
    explains: "Full marks if the number inside the tags is within 1 of the sum, so 7 6 and 7 8 pass for 77.",
  },
};
const SUGGESTED_AUTO_CHECK_EVERY = 50;
const CHECK_SAMPLES = 4;

const noteStyle = {
  marginTop: 12,
  padding: "8px 12px",
  border: "1px solid var(--stroke-strong)",
  borderRadius: 8,
};

const errorStyle = { ...noteStyle, borderColor: "rgba(239, 68, 68, 0.7)", color: "#fca5a5" };

function advantageColor(adv: number) {
  const strength = Math.min(Math.abs(adv) / 2, 1);
  const alpha = 0.12 + 0.5 * strength;
  return adv >= 0
    ? `rgba(34, 197, 94, ${alpha})`
    : `rgba(239, 68, 68, ${alpha})`;
}

function pct(x: number | undefined) {
  return x === undefined ? "-" : `${(x * 100).toFixed(1)}%`;
}

function trailingMean(values: number[], i: number, window: number) {
  const slice = values.slice(Math.max(0, i - window + 1), i + 1);
  return slice.reduce((s, v) => s + v, 0) / slice.length;
}

const plural = (n: number, word: string) => `${n.toLocaleString("en-US")} ${word}${n === 1 ? "" : "s"}`;

export default function RLPage() {
  const isDemo = useDemoMode();
  const [checkpoints, setCheckpoints] = useState<Checkpoint[]>([]);
  const [selectedCheckpoint, setSelectedCheckpoint] = useState("");
  // How many tokens the arithmetic task takes with the chosen checkpoint's tokenizer.
  const [arithmeticLengths, setArithmeticLengths] = useState<ArithmeticLengths | null>(null);
  // The loaded model is a job like a pre-training run: its id, and its status.
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [session, setSession] = useState<Session | null>(null);
  const [job, setJob] = useState<JobStatus | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [learningRate, setLearningRate] = useState(3e-5);
  const [beta, setBeta] = useState(0.02);
  const [digits, setDigits] = useState(3);
  const [problems, setProblems] = useState(8);
  const [group, setGroup] = useState(8);
  const [temperature, setTemperature] = useState(1.0);
  const [maxNew, setMaxNew] = useState(16);
  const [room, setRoom] = useState(DEFAULT_ROOM);
  const [marker, setMarker] = useState<Marker>("strict");
  const [markerSwitches, setMarkerSwitches] = useState<MarkerSwitch[]>([]);
  const [target, setTarget] = useState(DEFAULT_TARGET);
  const [autoCheck, setAutoCheck] = useState(false);
  const [autoCheckEvery, setAutoCheckEvery] = useState(SUGGESTED_AUTO_CHECK_EVERY);
  const [fixedA, setFixedA] = useState("");
  const [fixedB, setFixedB] = useState("");

  // A request that holds the model: Sample only, Reset weights, Save, the check.
  const [busy, setBusy] = useState(false);
  const [latest, setLatest] = useState<RoundResult | null>(null);
  const [history, setHistory] = useState<UpdatePoint[]>([]);
  const [autoChecks, setAutoChecks] = useState<AutoCheck[]>([]);
  const [check, setCheck] = useState<Check | null>(null);
  const [checkProgress, setCheckProgress] = useState<CheckProgress | null>(null);
  const [checking, setChecking] = useState(false);
  const [savedPath, setSavedPath] = useState<string | null>(null);
  // A job of another kind (pre-training or SFT) that holds the machine.
  const [otherJob, setOtherJob] = useState<CurrentJob | null>(null);

  const { activeSection, setActiveSection } = useScrollSpy(rlSections);

  const isRunning = job?.status === "running";
  const isPaused = job?.status === "paused";

  useEffect(() => {
    fetchJson<{ checkpoints: Checkpoint[] }>("/api/checkpoints")
      .then((data) => setCheckpoints(data.checkpoints))
      .catch((err) => setLoadError((err as Error).message));
  }, []);

  useEffect(() => {
    if (!selectedCheckpoint) {
      setArithmeticLengths(null);
      return;
    }
    fetchJson<{ arithmetic?: ArithmeticLengths }>(`/api/checkpoints/${encodeURIComponent(selectedCheckpoint)}`)
      .then((data) => setArithmeticLengths(data.arithmetic ?? null))
      .catch(() => setArithmeticLengths(null));
  }, [selectedCheckpoint]);

  // Max new tokens must hold a whole answer, closing tag included, and how
  // many tokens that takes depends on the tokenizer and the number of digits.
  // Set it whenever either changes; a value moved by hand afterwards is kept.
  const maxNewLimit = rlNewTokensLimit(arithmeticLengths, digits, room);
  const maxNewSetFor = useRef<string | null>(null);
  useEffect(() => {
    if (!maxNewLimit || isRunning) return;
    const key = `${selectedCheckpoint}|${digits}|${room}`;
    if (maxNewSetFor.current === key) return;
    maxNewSetFor.current = key;
    setMaxNew(maxNewLimit.suggested);
  }, [maxNewLimit?.suggested, selectedCheckpoint, digits, room, isRunning]);
  const maxNewTooFew = maxNewLimit !== null && maxNew < maxNewLimit.needed;

  // Fine-tuned checkpoints first: the RL tab expects a model that has already
  // learned the answer format.
  const sortedCheckpoints = useMemo(() => {
    const rank = (c: Checkpoint) =>
      c.stage === "sft" ? 0 : c.stage === "rl" ? 1 : 2;
    return checkpoints
      .slice()
      .sort((a, b) => rank(a) - rank(b) || b.mtime - a.mtime);
  }, [checkpoints]);

  const clearRun = () => {
    setLatest(null);
    setHistory([]);
    setAutoChecks([]);
    setCheck(null);
    setCheckProgress(null);
    setSavedPath(null);
    setMarkerSwitches([]);
  };

  const forgetSession = () => {
    setSessionId(null);
    setSession(null);
    setJob(null);
    clearRun();
  };

  // Rebuild the page from the job's whole history (sent first on every
  // connection, so this also restores the page after a reload or a drop).
  const applySnapshot = (snap: Record<string, any>) => {
    const load = snap.settings?.load ?? {};
    const round = snap.settings?.round;
    if (load.checkpoint_id) setSelectedCheckpoint(load.checkpoint_id);
    if (load.learning_rate) setLearningRate(load.learning_rate);
    setBeta(round?.beta ?? load.beta ?? 0.02);
    if (round) {
      setDigits(round.digits);
      setGroup(round.group);
      setProblems(round.problems);
      setTemperature(round.temperature);
      setMaxNew(round.max_new_tokens);
      setMarker(round.marker ?? "strict");
      // Keep the run's own max new tokens rather than resetting it to fit.
      maxNewSetFor.current = `${load.checkpoint_id}|${round.digits}|${room}`;
    }
    if (snap.settings?.target) setTarget(snap.settings.target);
    if (snap.settings?.auto_check_every) {
      setAutoCheck(true);
      setAutoCheckEvery(snap.settings.auto_check_every);
    }
    setSession(snap.session ?? null);
    setJob(snap.job ?? null);
    setHistory(snap.metrics ?? []);
    setLatest(snap.latest_round ?? null);
    setAutoChecks(snap.evals ?? []);
    setCheck(snap.check ?? null);
    setCheckProgress(snap.check_progress ?? null);
    setSavedPath(snap.saved_path ?? null);
    setMarkerSwitches(snap.marker_switches ?? []);
  };

  const handleJobEvent = (type: string, payload: any) => {
    if (type === "snapshot") {
      applySnapshot(payload);
    } else if (type === "status") {
      setJob((prev) => (prev ? { ...prev, ...payload } : payload));
    } else if (type === "metrics") {
      const { round, ...point } = payload;
      setLatest(round);
      setHistory((prev) => {
        const last = prev[prev.length - 1]?.iter ?? 0;
        return point.iter > last ? [...prev, point as UpdatePoint] : prev;
      });
      setJob((prev) => (prev ? { ...prev, iter: point.iter, max_iters: point.max_iters } : prev));
    } else if (type === "marker") {
      setMarkerSwitches((prev) => [...prev, payload as MarkerSwitch]);
    } else if (type === "eval") {
      setAutoChecks((prev) => [...prev, payload as AutoCheck]);
    } else if (type === "check_progress") {
      setCheckProgress(payload.finished ? null : payload);
    } else if (type === "done") {
      // Stopped, perhaps from another tab: the model is gone.
      if (payload?.status === "canceled") forgetSession();
    } else if (type === "error") {
      setError(payload?.message || "Reinforcement learning error");
    }
  };

  const { status: streamStatus } = useJobStream(
    sessionId ? `/api/rl/sessions/${sessionId}/events` : undefined,
    handleJobEvent
  );

  // On every visit, find the loaded model if there is one; its event stream
  // then rebuilds the page, so a reload carries on where it left off.
  useEffect(() => {
    if (isDemo) return;
    let cancelled = false;
    fetchCurrentJob()
      .then((current) => {
        if (cancelled || !current) return;
        if (current.kind === "rl") {
          setSessionId(current.job_id);
        } else if (current.active) {
          setOtherJob(current);
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [isDemo]);

  const post = <T,>(path: string, body: object = {}) =>
    fetchJson<T>(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });

  // Unload the model: frees both copies of it on the server.
  const unloadModel = async () => {
    if (!sessionId) return;
    setBusy(true);
    try {
      await stopJob(sessionId);
    } catch (err) {
      setError(readApiError(err));
    } finally {
      forgetSession();
      setBusy(false);
    }
  };

  const loadModel = async () => {
    if (!selectedCheckpoint) return;
    setLoading(true);
    setLoadError(null);
    setError(null);
    forgetSession();
    try {
      const data = await post<Session>("/api/rl/sessions", {
        checkpoint_id: selectedCheckpoint,
        learning_rate: learningRate,
        beta,
      });
      setOtherJob(null);
      setSession(data);
      setSessionId(data.session_id);
    } catch (err) {
      setLoadError(readApiError(err));
      fetchCurrentJob()
        .then((current) => setOtherJob(current && current.kind !== "rl" && current.active ? current : null))
        .catch(() => {});
    } finally {
      setLoading(false);
    }
  };

  const roundSettings = () => ({
    digits,
    group,
    problems,
    max_new_tokens: maxNew,
    temperature,
    beta,
    marker,
  });

  // What Start, Resume and Step send: the settings for the next rounds.
  const runBody = () => ({
    target,
    auto_check_every: autoCheck ? autoCheckEvery : 0,
    round: roundSettings(),
  });

  const startOrPause = async () => {
    if (!sessionId) return;
    setError(null);
    try {
      if (isRunning) {
        await post(`/api/rl/sessions/${sessionId}/pause`);
      } else {
        await post(`/api/rl/sessions/${sessionId}/run`, runBody());
      }
    } catch (err) {
      setError(readApiError(err));
    }
  };

  // Exactly one update. Its result arrives as an event, like a running update's.
  const stepOnce = async () => {
    if (!sessionId) return;
    setError(null);
    try {
      await post(`/api/rl/sessions/${sessionId}/step`, runBody());
    } catch (err) {
      setError(readApiError(err));
    }
  };

  const withBusy = async (action: () => Promise<void>) => {
    if (!sessionId) return;
    setBusy(true);
    setError(null);
    try {
      await action();
    } catch (err) {
      setError(readApiError(err));
    } finally {
      setBusy(false);
    }
  };

  const sampleOnly = () =>
    withBusy(async () => {
      const body: Record<string, unknown> = { ...roundSettings(), train: false };
      if (fixedA !== "" && fixedB !== "") {
        body.a = Number(fixedA);
        body.b = Number(fixedB);
      }
      setLatest(await post<RoundResult>(`/api/rl/sessions/${sessionId}/sample`, body));
    });

  const resetWeights = () =>
    withBusy(async () => {
      await post(`/api/rl/sessions/${sessionId}/reset`);
      clearRun();
      setJob((prev) => (prev ? { ...prev, iter: 0 } : prev));
    });

  const saveCheckpoint = () =>
    withBusy(async () => {
      const data = await post<{ path: string }>(`/api/rl/sessions/${sessionId}/save`);
      setSavedPath(data.path);
      const list = await fetchJson<{ checkpoints: Checkpoint[] }>("/api/checkpoints");
      setCheckpoints(list.checkpoints);
    });

  // Both models, unseen and training-pool problems, in one request. The bar
  // fills from the progress the server sends as it scores each answer.
  const runHeldOut = async () => {
    if (!sessionId) return;
    setChecking(true);
    setError(null);
    try {
      setCheck(
        await post<Check>(`/api/rl/sessions/${sessionId}/check`, {
          digits,
          samples: CHECK_SAMPLES,
          temperature,
          max_new_tokens: maxNew,
          marker,
        })
      );
    } catch (err) {
      setError(readApiError(err));
    } finally {
      setChecking(false);
      setCheckProgress(null);
    }
  };

  const findResult = (which: "policy" | "ref", heldOut: boolean) =>
    check?.results.find((r) => r.which === which && r.held_out === heldOut);

  // Averages over the last 10 updates, so one lucky round doesn't jump the line.
  const chartData = useMemo(() => {
    const correct = history.map((h) => h.correct_rate);
    const marks = history.map((h) => h.marks_rate ?? h.correct_rate);
    const digitsWritten = history.map((h) => h.digits_per_answer ?? 0);
    const unseen = new Map(autoChecks.map((c) => [c.iter, c.correct_rate]));
    return history.map((h, i) => ({
      step: h.iter,
      marks_avg: trailingMean(marks, i, 10),
      correct_avg: trailingMean(correct, i, 10),
      digits_avg: trailingMean(digitsWritten, i, 10),
      kl: h.kl,
      ...(unseen.has(h.iter) ? { unseen: unseen.get(h.iter)! } : {}),
    }));
  }, [history, autoChecks]);
  const lastPoint = chartData[chartData.length - 1];
  const switchLines = markerSwitches.map((sw) => ({ x: sw.iter, label: `${MARKERS[sw.marker].name} from here` }));

  const updatesApplied = job?.iter ?? 0;
  const progress = job && job.max_iters ? Math.min(job.iter / job.max_iters, 1) : 0;
  // Buttons that need the model to themselves: not while it trains.
  const disabled = isDemo || !sessionId || busy || isRunning;
  const checkRunning = checking || checkProgress !== null;

  // Whether the table still describes the model as it is now.
  const updatesSinceCheck = check ? updatesApplied - check.step : 0;
  const checkSettingsMatch =
    check !== null &&
    check.settings.digits === digits &&
    check.settings.temperature === temperature &&
    check.settings.max_new_tokens === maxNew &&
    (check.settings.marker ?? "strict") === marker;
  const checkStale = check !== null && (updatesSinceCheck !== 0 || !checkSettingsMatch);
  const staleReason =
    updatesSinceCheck > 0
      ? `run before the last ${plural(updatesSinceCheck, "update")}`
      : updatesSinceCheck < 0
      ? "run before the weights were reset"
      : "run with different settings";
  const unseenCount = findResult("ref", true)?.n_problems ?? findResult("policy", true)?.n_problems;
  const poolCount = findResult("ref", false)?.n_problems ?? findResult("policy", false)?.n_problems;

  return (
    <div className="page-with-nav">
      <SideNav
        sections={rlSections}
        activeId={activeSection}
        onNavigate={setActiveSection}
        ariaLabel="Reinforcement learning sections"
      />
      <div className="page-content">
        <section id="checkpoint" className="section scroll-section">
          <div className="section-title">
            <h2>Select Model</h2>
            <p>
              Pick a checkpoint to improve with reinforcement learning (GRPO).
            </p>
          </div>
          <div className="card">
            <p style={{ marginTop: 0 }}>
              RL needs a model that already answers in the right format and is
              right some of the time. GRPO learns only from differences between
              answers to the same question: if every answer is wrong, or every
              answer is right, there is nothing to learn from. So first go to{" "}
              <Link href="/finetune" className="text-link">
                Supervised Fine-Tuning
              </Link>
              , pick a checkpoint whose tokenizer can write the arithmetic
              prompt (the GPT-2 tiktoken tokenizer, or a character tokenizer
              pre-trained with <b>Symbols for sums</b> ticked), and choose the{" "}
              <b>Arithmetic</b> dataset. Then load the result here.
            </p>
            <div className="inline-row">
              <select
                value={selectedCheckpoint}
                onChange={(event) => setSelectedCheckpoint(event.target.value)}
                disabled={busy || loading || Boolean(sessionId)}
              >
                <option value="">Select checkpoint</option>
                {sortedCheckpoints.map((ckpt) => (
                  <option key={ckpt.id} value={ckpt.id}>
                    {
                      STAGE_LABEL[
                        ckpt.stage ?? (ckpt.is_finetuned ? "sft" : "pretrain")
                      ]
                    }{" "}
                    · {formatCheckpointTimestamp(new Date(ckpt.mtime * 1000))} ·{" "}
                    {ckpt.run_id}/{ckpt.name}
                  </option>
                ))}
              </select>
              {sessionId ? (
                <button
                  className="secondary"
                  onClick={unloadModel}
                  disabled={isDemo || busy}
                  title="Stop this session and free its model, so you can load another or start other training"
                >
                  Stop / Unload
                </button>
              ) : (
                <button
                  className="primary"
                  onClick={loadModel}
                  disabled={isDemo || !selectedCheckpoint || loading || busy || Boolean(otherJob)}
                >
                  {loading ? "Loading..." : "Load"}
                </button>
              )}
            </div>
            {isDemo && (
              <p className="badge demo-badge">
                Demo mode: RL training disabled.
              </p>
            )}
            {!sessionId && otherJob && (
              <p className="run-note">
                {JOB_KIND_LABELS[otherJob.kind]} is using the machine ({describeJobProgress(otherJob)}). Stop it on{" "}
                <Link href={otherJob.page} className="text-link">
                  its page
                </Link>{" "}
                before loading a model here.
              </p>
            )}
            {!sessionId && arithmeticLengths?.problem && (
              <p style={errorStyle}>{arithmeticLengths.problem}</p>
            )}
            {loadError && <p style={errorStyle}>{loadError}</p>}
            {session && (
              <div style={{ marginTop: 16 }}>
                <ModelConfigSummary
                  config={session.cfg}
                  summaryItems={[
                    { label: "params", value: `${session.param_count_m}M` },
                    { label: "tokenizer", value: session.tokenizer_type },
                    { label: "n_layers", value: session.cfg.n_layers || "-" },
                  ]}
                />
                <p style={{ marginBottom: 0 }}>
                  Every question looks like this, and a correct answer like
                  this:
                </p>
                <pre className="code-block">
                  {session.example_prompt + session.example_answer}
                </pre>
                {!session.is_finetuned && (
                  <p style={noteStyle}>
                    This checkpoint has not been through supervised fine-tuning. It has probably
                    never seen the answer format, so every answer will score the
                    same and GRPO will have nothing to learn from.
                  </p>
                )}
              </div>
            )}
          </div>
        </section>

        <section id="settings" className="section scroll-section">
          <div className="section-title">
            <h2>Settings</h2>
            <p>What it trains on, and how hard it pushes.</p>
          </div>
          <div className="card">
            <fieldset disabled={isRunning} style={{ border: 0, padding: 0, margin: 0 }}>
              <div role="radiogroup" aria-label="Marker" className="grid-2" style={{ marginBottom: 16 }}>
                {(Object.keys(MARKERS) as Marker[]).map((key) => (
                  <label
                    key={key}
                    style={{
                      display: "block",
                      padding: "12px 14px",
                      borderRadius: 10,
                      cursor: "pointer",
                      border: `2px solid ${marker === key ? "var(--accent)" : "var(--stroke-strong)"}`,
                    }}
                  >
                    <span style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 700 }}>
                      <input
                        type="radio"
                        name="marker"
                        value={key}
                        checked={marker === key}
                        onChange={() => setMarker(key)}
                        style={{ width: "auto" }}
                      />
                      {MARKERS[key].name}
                    </span>
                    <span style={{ display: "block", marginTop: 6, color: "var(--ink-2)", textTransform: "none" }}>
                      {MARKERS[key].explains}
                    </span>
                  </label>
                ))}
              </div>
              {sessionId && updatesApplied > 0 && (
                <p style={{ marginTop: 0, color: "var(--ink-2)" }}>
                  A new marker takes effect from the next update, on the model as it is now. Nothing is reloaded.
                </p>
              )}
              <div className="grid-2">
                <RangeSlider
                  label="Digits per number"
                  value={digits}
                  min={1}
                  max={4}
                  onChange={setDigits}
                  valueLabel={`up to ${digits}`}
                />
                <RangeSlider
                  label="Problems per update"
                  value={problems}
                  min={1}
                  max={16}
                  onChange={setProblems}
                  valueLabel={String(problems)}
                />
                <RangeSlider
                  label="Answers per problem (group size G)"
                  value={group}
                  min={2}
                  max={16}
                  onChange={setGroup}
                  valueLabel={String(group)}
                />
                <RangeSlider
                  label="Temperature"
                  value={temperature}
                  min={0.3}
                  max={1.6}
                  step={0.05}
                  onChange={setTemperature}
                  valueLabel={temperature.toFixed(2)}
                />
                <RangeSlider
                  label={
                    <>
                      KL penalty (<span style={{ textTransform: "none" }}>β</span>)
                    </>
                  }
                  value={beta}
                  min={0}
                  max={0.2}
                  step={0.005}
                  onChange={setBeta}
                  valueLabel={beta.toFixed(3)}
                />
                <div>
                  <RangeSlider
                    label="Max new tokens"
                    value={maxNew}
                    min={8}
                    max={160}
                    step={2}
                    onChange={setMaxNew}
                    valueLabel={String(maxNew)}
                  />
                  <RangeSlider
                    label="Room for answers (× a right answer's length)"
                    value={room}
                    min={1}
                    max={8}
                    onChange={setRoom}
                    valueLabel={`${room}×`}
                  />
                  {maxNewTooFew && (
                    <p className="run-note is-warning" role="alert">
                      {maxNew} tokens is too few. With this tokenizer a whole answer with numbers of up to {digits}{" "}
                      digits takes {maxNewLimit!.needed} tokens, closing tag included, so answers get cut off before
                      the tag and score as unformatted. Use at least {maxNewLimit!.needed}.
                    </p>
                  )}
                </div>
                <div>
                  <label>Learning rate (applies when you load)</label>
                  <select
                    value={learningRate}
                    onChange={(e) => setLearningRate(Number(e.target.value))}
                    disabled={Boolean(sessionId)}
                  >
                    <option value={1e-5}>1e-5</option>
                    <option value={3e-5}>3e-5 (default)</option>
                    <option value={1e-4}>1e-4</option>
                    <option value={3e-4}>3e-4 (watch it collapse)</option>
                  </select>
                </div>
              </div>
            </fieldset>
            <p style={{ marginBottom: 0 }}>
              <b>Problems per update</b> matters more than it looks. With one
              problem per update, the gradient is mostly noise: the optimiser
              takes a full-sized step in a random direction, and the model
              drifts without improving. Averaging over eight problems lets the
              signal through. Try 1 and watch the drift climb while accuracy
              goes nowhere.
            </p>
            <p style={{ marginBottom: 0 }}>
              <b>Max new tokens</b> is set to fit the longest answer with this
              checkpoint&apos;s tokenizer, and again when you change the digits.
              Settings are fixed while training runs; pause to change them.
            </p>
          </div>
        </section>

        <section id="understand" className="section scroll-section">
          <div className="section-title">
            <h2>Understand</h2>
            <p>The group is its own yardstick.</p>
          </div>
          <div className="card">
            <details className="expander">
              <summary>How a round works</summary>
              <div className="expander-content">
                <ol>
                  <li>
                    Draw fresh random problems. Training never repeats a fixed
                    question.
                  </li>
                  <li>
                    Ask the model each question G times, sampling at the
                    temperature above.
                  </li>
                  <li>
                    Score each answer with a program, not a learned model: 0.2
                    if the right number appears anywhere, 0.3 for using the{" "}
                    <code>&lt;answer&gt;</code> tags, and 1.0 more if the number
                    in the tags is right.
                  </li>
                  <li>
                    Compare each score with its group&apos;s mean. Above the
                    mean is a positive advantage.
                  </li>
                  <li>
                    Push up every token of the above-average answers and push
                    down every token of the below-average ones, with a penalty
                    for drifting from the starting model.
                  </li>
                </ol>
              </div>
            </details>
            <details className="expander">
              <summary>Equations</summary>
              <div className="expander-content">
                <MarkdownBlock content={grpoEquations} />
              </div>
            </details>
          </div>
        </section>

        <section id="train" className="section scroll-section">
          <div className="section-title">
            <h2>Train</h2>
            <p>Run until the target, or one update at a time with Step.</p>
          </div>
          <TrainingControls
            job={job}
            isRunning={isRunning}
            isPaused={isPaused}
            disabled={isDemo || !sessionId}
            disabledReason={
              isDemo ? "Demo mode: RL training disabled." : !sessionId ? "Load a checkpoint above to train it." : undefined
            }
            progress={progress}
            startLabel="Start"
            primaryLabel={isPaused && updatesApplied === 0 ? "Start" : undefined}
            error={error}
            onPrimary={startOrPause}
            onStep={stepOnce}
            onReset={unloadModel}
            resetLabel="Stop / Unload"
          />
          {streamStatus === "reconnecting" && (
            <p className="run-note is-warning">Lost the connection to the server. Reconnecting…</p>
          )}
          {isPaused && job && updatesApplied > 0 && updatesApplied >= job.max_iters && (
            <p className="run-note">
              Reached the target of {plural(job.max_iters, "update")}. The model is still loaded: raise the target and
              press Resume to train further, or Step, check or save it.
            </p>
          )}
          <div className="card">
            <div className="grid-2">
              <div>
                <label htmlFor="rl-target">Train until update</label>
                <input
                  id="rl-target"
                  type="number"
                  min={1}
                  value={target}
                  disabled={isRunning}
                  onChange={(event) => setTarget(Number(event.target.value))}
                />
              </div>
              <div>
                <label style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <input
                    type="checkbox"
                    checked={autoCheck}
                    disabled={isRunning}
                    onChange={(event) => setAutoCheck(event.target.checked)}
                    style={{ width: "auto" }}
                  />
                  Held-out check every (updates)
                </label>
                <input
                  aria-label="Updates between automatic held-out checks"
                  type="number"
                  min={1}
                  value={autoCheckEvery}
                  disabled={isRunning || !autoCheck}
                  onChange={(event) => setAutoCheckEvery(Number(event.target.value))}
                />
              </div>
            </div>
            <p style={{ color: "var(--ink-2)" }}>
              With the automatic check on, training stops every {plural(autoCheckEvery, "update")} to score the
              current model on the unseen problems, and the score appears as a line on the Progress chart. Each
              check answers each problem {CHECK_SAMPLES} times, so it takes a few seconds.
            </p>
            <div className="inline-row" style={{ marginBottom: 12 }}>
              <button className="secondary" onClick={sampleOnly} disabled={disabled}>
                Sample only
              </button>
              <button className="secondary" onClick={resetWeights} disabled={disabled}>
                Reset weights
              </button>
              <button className="secondary" onClick={saveCheckpoint} disabled={disabled || updatesApplied === 0}>
                Save checkpoint
              </button>
            </div>
            <div className="grid-2" style={{ marginTop: 12 }}>
              <div>
                <label>Try one question (Sample only): a</label>
                <input
                  type="number"
                  value={fixedA}
                  onChange={(e) => setFixedA(e.target.value)}
                  placeholder="428"
                />
              </div>
              <div>
                <label>b</label>
                <input
                  type="number"
                  value={fixedB}
                  onChange={(e) => setFixedB(e.target.value)}
                  placeholder="357"
                />
              </div>
            </div>
            <p style={{ marginBottom: 0 }}>
              <b>Sample only</b> asks and scores, then stops: the weights do not
              change. A fixed question is used only here. Training always draws
              fresh problems, because repeating one question teaches an answer,
              not a skill.
            </p>
            {savedPath && (
              <p style={noteStyle}>
                Saved to {savedPath}. It now appears on the Inference tab.
              </p>
            )}
          </div>
        </section>

        <section id="rounds" className="section scroll-section">
          <div className="section-title">
            <h2>Latest Round</h2>
            <p>Every answer, every token, and which way it gets pushed.</p>
          </div>
          <div className="card">
            {!latest ? (
              <p style={{ margin: 0 }}>
                Press Sample only, Step or Start to see a round.
              </p>
            ) : (
              <>
                <div className="grid-3" style={{ marginBottom: 12 }}>
                  <StatCard
                    label={`Full marks (${MARKERS[latest.marker ?? "strict"].name.toLowerCase()})`}
                    value={pct(latest.marks_rate ?? latest.correct_rate)}
                  />
                  <StatCard label="Truly correct" value={pct(latest.correct_rate)} />
                  <StatCard
                    label="Digits per answer"
                    value={latest.digits_per_answer !== undefined ? latest.digits_per_answer.toFixed(1) : "-"}
                  />
                </div>
                {latest.update && (
                  <div className="grid-3" style={{ marginBottom: 12 }}>
                    <StatCard
                      label="Loss"
                      value={latest.update.loss.toFixed(4)}
                    />
                    <StatCard
                      label="Drift from start (KL)"
                      value={latest.update.kl.toFixed(4)}
                    />
                    <StatCard
                      label="Grad norm"
                      value={latest.update.grad_norm.toFixed(3)}
                    />
                  </div>
                )}
                {latest.groups.map((g, gi) => (
                  <details key={gi} className="expander" open={gi === 0}>
                    <summary>
                      {g.summary.question.replace(/\n/g, " ")} →{" "}
                      {g.summary.target} ·{" "}
                      {g.answers.filter((a) => a.full_marks ?? a.correct).length}/
                      {g.answers.length} full marks ·{" "}
                      {g.answers.filter((a) => a.correct).length}/
                      {g.answers.length} truly correct · group mean{" "}
                      {g.summary.mean.toFixed(2)}
                    </summary>
                    <div className="expander-content">
                      {g.summary.std === 0 && (
                        <p style={noteStyle}>
                          Every answer scored the same, so every advantage is
                          zero. This group teaches nothing.
                        </p>
                      )}
                      {g.answers.map((a, ai) => {
                        // Full marks for a wrong answer: the marker was fooled.
                        const fooled = Boolean(a.full_marks) && !a.correct;
                        return (
                        <div
                          key={ai}
                          className="flex-between"
                          data-fooled={fooled || undefined}
                          style={{
                            gap: 12,
                            padding: fooled ? "4px 8px" : "4px 0",
                            borderBottom: "1px solid var(--stroke)",
                            ...(fooled
                              ? { background: "rgba(250, 204, 21, 0.15)", outline: "2px solid #facc15", borderRadius: 6 }
                              : {}),
                          }}
                        >
                          <div
                            style={{
                              fontFamily:
                                "var(--font-mono), IBM Plex Mono, SFMono-Regular, Menlo, monospace",
                              lineHeight: 1.9,
                            }}
                          >
                            {a.tokens.map((t, ti) => (
                              <span
                                key={ti}
                                title={`token ${ti}: ${JSON.stringify(t)}`}
                                style={{
                                  background: advantageColor(a.advantage),
                                  padding: "2px 4px",
                                  marginRight: 2,
                                  borderRadius: 4,
                                  whiteSpace: "pre",
                                }}
                              >
                                {t}
                              </span>
                            ))}
                          </div>
                          <span
                            className="badge"
                            style={{ whiteSpace: "nowrap" }}
                          >
                            marker: {a.full_marks ?? a.correct ? "full marks" : a.format_ok ? "part marks" : "no tags"} ·
                            really: {a.correct ? "right" : "wrong"} · r={a.reward.toFixed(1)} · A=
                            {a.advantage >= 0 ? "+" : ""}
                            {a.advantage.toFixed(2)}
                          </span>
                        </div>
                        );
                      })}
                    </div>
                  </details>
                ))}
                <p style={{ marginBottom: 0 }}>
                  <b>The colour is the advantage.</b> Every token in one answer
                  has the same colour: green answers beat their group and all
                  their tokens get pushed up; red ones get pushed down,
                  including tokens that were fine. GRPO never asks which token
                  made an answer right. Across many rounds, tokens that keep
                  showing up in good answers are pushed up more often than down.
                </p>
              </>
            )}
          </div>
        </section>

        <section id="progress" className="section scroll-section">
          <div className="section-title">
            <h2>Progress</h2>
            <p>On the training problems, update by update.</p>
          </div>
          <div className="card">
            <div className="grid-3" style={{ marginBottom: 12 }}>
              <StatCard label="Updates applied" value={updatesApplied} />
              <StatCard label="Marks awarded (last 10)" value={lastPoint ? pct(lastPoint.marks_avg) : "-"} />
              <StatCard label="Truly correct (last 10)" value={lastPoint ? pct(lastPoint.correct_avg) : "-"} />
            </div>
            <div style={{ display: "flex", gap: 16, alignItems: "stretch", flexWrap: "wrap" }}>
              <div style={{ flex: "1 1 480px", minWidth: 0 }}>
                <LineChart
                  data={chartData}
                  xKey="step"
                  xLabel="update"
                  yDomain={[0, 1]}
                  referenceLines={switchLines}
                  lines={[
                    { dataKey: "marks_avg", name: "Marks awarded", color: "#f97316", width: 5 },
                    { dataKey: "correct_avg", name: "Truly correct", color: "#38bdf8", width: 5 },
                    ...(autoChecks.length
                      ? [{ dataKey: "unseen", name: "Unseen problems correct (held-out check)", color: "#4ade80" }]
                      : []),
                  ]}
                />
              </div>
              <div
                aria-label="Digits per answer, last 10 updates"
                style={{
                  flex: "0 0 200px",
                  display: "flex",
                  flexDirection: "column",
                  justifyContent: "center",
                  alignItems: "center",
                  borderRadius: 12,
                  border: "1px solid var(--stroke-strong)",
                  padding: 16,
                  textAlign: "center",
                }}
              >
                <div style={{ fontSize: "3.5rem", fontWeight: 700, lineHeight: 1, fontVariantNumeric: "tabular-nums" }}>
                  {lastPoint ? lastPoint.digits_avg.toFixed(1) : "-"}
                </div>
                <div style={{ marginTop: 8, color: "var(--ink-2)" }}>digits per answer, last 10 updates</div>
              </div>
            </div>
            <p style={{ color: "var(--ink-2)" }}>
              <b>Marks awarded</b> is the share of answers the active marker gave full marks; <b>truly correct</b> is
              the share exactly right inside the tags. With the strict marker the two lines are the same. If they
              split, the model is earning marks without getting sums right, and its answers usually grow longer.
            </p>
            <LineChart
              data={chartData}
              xKey="step"
              xLabel="update"
              lines={[
                {
                  dataKey: "kl",
                  name: "Drift from start (KL)",
                  color: "#a78bfa",
                },
              ]}
            />
            <p style={{ marginBottom: 0 }}>
              These are the problems the model is training on, so they are not a
              clean measure of learning. Every update draws new ones, and some
              are harder than others, so the lines wobble. Use the
              held-out check below, or turn on the automatic one above, to see
              whether the model really improved.
            </p>
          </div>
        </section>

        <section id="held-out" className="section scroll-section">
          <div className="section-title">
            <h2>Held-out Check</h2>
            <p>Problems neither SFT nor RL ever saw.</p>
          </div>
          <div className="card">
            <p style={{ marginTop: 0 }}>
              About one problem in ten is set aside by a fixed rule, and neither
              the arithmetic dataset nor RL training ever uses it. One press
              scores up to {session?.eval_set_size ?? 64} of those, and as many problems from the training pool for
              contrast, each answered {CHECK_SAMPLES} times. It scores both the starting
              model, which is still in memory as the frozen copy the KL penalty
              compares against, and the model as it is now.
            </p>
            <button
              className="primary"
              onClick={runHeldOut}
              disabled={isDemo || !sessionId || checkRunning}
            >
              {checkRunning ? "Checking..." : "Run held-out check"}
            </button>
            {checkProgress && (
              <div style={{ marginTop: 12 }}>
                <ProgressStatus status="running" done={checkProgress.done} total={checkProgress.total} />
                <p style={{ color: "var(--ink-2)", margin: "6px 0 0" }}>
                  {checkProgress.label === "automatic check" ? "Automatic check" : "Held-out check"}: answers scored
                  {isRunning ? ". Training waits until it finishes." : "."}
                </p>
              </div>
            )}
            {check && (
              <div
                style={{ marginTop: 16, opacity: checkStale ? 0.55 : 1, transition: "opacity 0.2s" }}
                aria-label={checkStale ? "Out-of-date held-out check" : "Held-out check"}
              >
                <p style={{ margin: "0 0 8px", color: "var(--ink-2)" }}>
                  Correct means exactly right inside the tags, whichever marker is training. Measured at{" "}
                  {check.settings.digits} digit{check.settings.digits === 1 ? "" : "s"} per number (every
                  problem uses numbers of exactly that many digits), temperature{" "}
                  {check.settings.temperature.toFixed(2)}, {check.settings.max_new_tokens} max new tokens,{" "}
                  {check.settings.samples} answers per problem.
                </p>
                {checkStale && (
                  <p className="run-note is-warning" style={{ marginTop: 0 }}>
                    Out of date: {staleReason} · press to refresh
                  </p>
                )}
                <table className="table">
                  <thead>
                    <tr>
                      <th>Problems</th>
                      <th>Starting model</th>
                      <th>Current model · after {plural(check.step, "update")}</th>
                      <th>Current model&apos;s marks · {MARKERS[check.settings.marker ?? "strict"].name.toLowerCase()}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[true, false].map((heldOut) => {
                      const ref = findResult("ref", heldOut);
                      const cur = findResult("policy", heldOut);
                      const count = heldOut ? unseenCount : poolCount;
                      return (
                        <tr key={String(heldOut)}>
                          <td>
                            {heldOut ? "Unseen (held out)" : "From the training pool"}
                            {count !== undefined && count < check.eval_set_size && (
                              <div style={{ color: "var(--ink-2)", fontSize: "0.9rem" }}>
                                only {count} distinct {heldOut ? "unseen" : "training-pool"} problems at this setting
                              </div>
                            )}
                          </td>
                          <td>{ref ? `${pct(ref.correct_rate)} correct` : "-"}</td>
                          <td>{cur ? `${pct(cur.correct_rate)} correct` : "-"}</td>
                          <td>{cur ? `${pct(cur.marks_rate ?? cur.correct_rate)} full marks` : "-"}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
            <p style={{ marginBottom: 0 }}>
              Gains on unseen problems mean the model got better at adding.
              Gains only on training-pool problems could just be memorising.
              {check && findResult("policy", true)
                ? ` Each number comes from ${findResult("policy", true)!.n} answers, so differences of a few percentage points are noise.`
                : " Each number comes from a few hundred answers, so differences of a few percentage points are noise."}
            </p>
          </div>
        </section>
      </div>
    </div>
  );
}
