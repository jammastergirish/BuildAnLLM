"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import CodePanel from "../../components/CodePanel";
import Heatmap from "../../components/Heatmap";
import LineChart from "../../components/LineChart";
import LogBox from "../../components/LogBox";
import RangeSlider from "../../components/RangeSlider";
import SideNav from "../../components/SideNav";
import StatCard from "../../components/StatCard";
import TokenSegments from "../../components/TokenSegments";
import TrainingControls from "../../components/TrainingControls";
import { SamplePayload } from "../../components/SampleTimeline";
import SamplesPanel, { SampleSettings } from "../../components/SamplesPanel";
import ModelConfigSummary from "../../components/ModelConfigSummary";
import GradientChart from "../../components/GradientChart";
import LossLandscape3D from "../../components/LossLandscape3D";
import { fetchJson, makeFormData, Checkpoint, CodeSnippet, JobStatus } from "../../lib/api";
import { useJobStream } from "../../lib/useJobStream";
import {
  CurrentJob,
  JOB_KIND_LABELS,
  appendThinned,
  describeJobProgress,
  fetchCurrentJob,
  readApiError,
  stopJob,
} from "../../lib/jobs";
import { useScrollSpy } from "../../lib/useScrollSpy";
import MarkdownBlock from "../../components/MarkdownBlock";
import { finetuneEquations, loraEquations } from "../../lib/equations";
import { formatDuration, formatTimestamp, formatCheckpointTimestamp } from "../../lib/time";
import { useDemoMode } from "../../lib/demo";
import { ArithmeticLengths, rlNewTokensLimit, sftLengthLimit } from "../../lib/arithmetic";

type MetricsPayload = {
  loss?: number;
  running_loss?: number;
  grad_norm?: number;
  aux_loss?: number;
  iter?: number;
  max_iters?: number;
  elapsed_time?: number;
  iter_per_sec?: number;
  eta_seconds?: number;
  layer_grads?: { layer: string; norm: number }[];
  trajectory?: { x: number; y: number; loss?: number };
};

// An empty prompt means the dataset's own fixed question.
const defaultSampleSettings: SampleSettings = { prompt: "", interval: 250, max_new_tokens: 60 };

// The log panel shows the newest lines only, so a long run can't fill the page.
const MAX_LOG_LINES = 300;

const finetuneSections = [
  { id: "checkpoint", label: "Checkpoint" },
  { id: "method", label: "Method" },
  { id: "training-data", label: "Training data" },
  { id: "hyperparameters", label: "Hyperparameters" },
  { id: "understand", label: "Understand" },
  { id: "train", label: "Train" },
  { id: "metrics", label: "Metrics" },
  { id: "samples", label: "Samples" },
  { id: "dynamics", label: "Dynamics" },
  { id: "inspect-batch", label: "Inspect batch" },
  { id: "eval-history", label: "Eval history" },
  { id: "logs", label: "Logs" },
];

export default function FinetunePage() {
  const isDemo = useDemoMode();
  const [checkpoints, setCheckpoints] = useState<Checkpoint[]>([]);
  const [selectedCheckpoint, setSelectedCheckpoint] = useState<string>("");
  const [checkpointConfig, setCheckpointConfig] = useState<Record<string, number | string | boolean> | null>(null);
  // How many tokens the arithmetic task takes with this checkpoint's tokenizer.
  const [arithmeticLengths, setArithmeticLengths] = useState<ArithmeticLengths | null>(null);
  const [method, setMethod] = useState<"full" | "lora">("full");
  const [loraConfig, setLoraConfig] = useState({
    lora_rank: 8,
    lora_alpha: 8,
    lora_dropout: 0,
    lora_target_modules: "all",
  });
  const [dataFile, setDataFile] = useState<File | null>(null);
  const [dataset, setDataset] = useState<"default" | "arithmetic">("default");
  const [csvPreview, setCsvPreview] = useState<string[][]>([]);
  const [csvHeaders, setCsvHeaders] = useState<string[]>([]);
  const [maxLength, setMaxLength] = useState(512);
  const [autoStart, setAutoStart] = useState(true);
  const [trainingParams, setTrainingParams] = useState({
    batch_size: 4,
    epochs: 3,
    max_steps_per_epoch: 200,
    learning_rate: 0.00001,
    weight_decay: 0.01,
    eval_interval: 50,
    eval_iters: 50,
    save_interval: 500,
  });
  const [job, setJob] = useState<JobStatus | null>(null);
  const [runOutput, setRunOutput] = useState<{ output_dir?: string | null; final_checkpoint?: string | null } | null>(null);
  // A job of another kind (pre-training or RL) that holds the machine.
  const [otherJob, setOtherJob] = useState<CurrentJob | null>(null);
  const [runUploadedFile, setRunUploadedFile] = useState<string | null>(null);
  const [metrics, setMetrics] = useState<MetricsPayload | null>(null);
  const [metricsHistory, setMetricsHistory] = useState<MetricsPayload[]>([]);
  const [evalHistory, setEvalHistory] = useState<Record<string, number>[]>([]);
  const [logs, setLogs] = useState<string[]>([]);
  const [sampleSettings, setSampleSettings] = useState<SampleSettings>(defaultSampleSettings);
  const [samples, setSamples] = useState<SamplePayload[]>([]);
  // The question a bundled dataset's samples complete when the prompt is left empty.
  const [datasetPrompt, setDatasetPrompt] = useState("");
  const [snippets, setSnippets] = useState<CodeSnippet[]>([]);
  const [snippetsLoading, setSnippetsLoading] = useState(false);
  const [isCreating, setIsCreating] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [inspectSample, setInspectSample] = useState(0);
  const [inspectData, setInspectData] = useState<{
    token_labels: string[];
    prompt_tokens: string[];
    response_tokens: string[];
  } | null>(null);
  const [attention, setAttention] = useState<number[][]>([]);
  const [attnLayer, setAttnLayer] = useState(0);
  const [attnHead, setAttnHead] = useState(0);
  const inspectThrottleRef = useRef(0);
  const inspectMaxTokens = 128;

  // New states for visualization
  const [activeLayerGrads, setActiveLayerGrads] = useState<{ layer: string; norm: number }[]>([]);
  const [trajectoryHistory, setTrajectoryHistory] = useState<{ x: number; y: number; loss?: number }[]>([]);

  useEffect(() => {
    fetchJson<{ checkpoints: Checkpoint[] }>("/api/checkpoints")
      .then((data) => setCheckpoints(data.checkpoints))
      .catch((err) => setError(readApiError(err)));
  }, []);

  useEffect(() => {
    if (!selectedCheckpoint) {
      setCheckpointConfig(null);
      setArithmeticLengths(null);
      return;
    }
    fetchJson<{ cfg: Record<string, number | string | boolean>; arithmetic?: ArithmeticLengths }>(
      `/api/checkpoints/${encodeURIComponent(selectedCheckpoint)}`
    )
      .then((data) => {
        setCheckpointConfig(data.cfg);
        setArithmeticLengths(data.arithmetic ?? null);
      })
      .catch((err) => setError(readApiError(err)));
  }, [selectedCheckpoint]);

  // With the arithmetic dataset, set Max Length to fit the longest problem
  // and its answer with this checkpoint's tokenizer. Once per choice of
  // checkpoint, so a value typed in afterwards is kept; a run being shown
  // keeps the length it was started with.
  const sftLimit = sftLengthLimit(arithmeticLengths);
  const maxLengthSetFor = useRef<string | null>(null);
  useEffect(() => {
    if (dataset !== "arithmetic") {
      maxLengthSetFor.current = null;
      return;
    }
    if (!sftLimit || job || maxLengthSetFor.current === selectedCheckpoint) return;
    maxLengthSetFor.current = selectedCheckpoint;
    setMaxLength(sftLimit.suggested);
    // A sample needs room for one whole answer; it stops at the closing tag.
    const answerLimit = rlNewTokensLimit(arithmeticLengths, arithmeticLengths?.sft_digits ?? 3);
    if (answerLimit) setSampleSettings((prev) => ({ ...prev, max_new_tokens: answerLimit.suggested }));
  }, [dataset, sftLimit?.suggested, selectedCheckpoint, job]);

  useEffect(() => {
    if (isDemo) return;
    fetchJson<{ prompt: string }>(`/api/finetune/sample-prompt?dataset=${dataset}`)
      .then((data) => setDatasetPrompt(data.prompt))
      .catch(() => setDatasetPrompt(""));
  }, [dataset, isDemo]);
  const maxLengthTooShort = dataset === "arithmetic" && !dataFile && sftLimit && maxLength < sftLimit.needed;

  useEffect(() => {
    if (!dataFile) {
      setCsvPreview([]);
      setCsvHeaders([]);
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      const text = String(reader.result || "");
      const lines = text.trim().split(/\r?\n/).slice(0, 6);
      const rows = lines.map((line) => line.split(","));
      setCsvHeaders(rows[0] || []);
      setCsvPreview(rows.slice(1));
    };
    reader.readAsText(dataFile);
  }, [dataFile]);

  const availableCheckpoints = useMemo(
    () =>
      checkpoints
        .filter((ckpt) => !ckpt.is_finetuned)
        .slice()
        .sort((a, b) => b.mtime - a.mtime),
    [checkpoints]
  );

  useEffect(() => {
    if (selectedCheckpoint || availableCheckpoints.length === 0) {
      return;
    }
    setSelectedCheckpoint(availableCheckpoints[0].id);
  }, [availableCheckpoints, selectedCheckpoint]);

  const ssePath = job ? `/api/finetune/jobs/${job.job_id}/events` : undefined;
  const withTimestamp = (message: string) => `[${formatTimestamp()}] ${message}`;
  const { activeSection, setActiveSection } = useScrollSpy(finetuneSections);

  // Show the form as the run was actually set up.
  const applyRunSettings = (settings: Record<string, any> | null | undefined) => {
    if (!settings || !settings.checkpoint_id) return;
    setSelectedCheckpoint(settings.checkpoint_id);
    setMethod(settings.use_lora ? "lora" : "full");
    setLoraConfig((prev) => ({
      ...prev,
      lora_rank: settings.lora_rank ?? prev.lora_rank,
      lora_alpha: settings.lora_alpha ?? prev.lora_alpha,
      lora_dropout: settings.lora_dropout ?? prev.lora_dropout,
      lora_target_modules: settings.lora_target_modules ?? prev.lora_target_modules,
    }));
    if (settings.max_length) setMaxLength(settings.max_length);
    // Keep the run's own max length rather than resetting it to fit.
    maxLengthSetFor.current = settings.checkpoint_id;
    if (settings.training) setTrainingParams((prev) => ({ ...prev, ...settings.training }));
    if (typeof settings.auto_start === "boolean") setAutoStart(settings.auto_start);
    if (settings.dataset === "default" || settings.dataset === "arithmetic") setDataset(settings.dataset);
    setRunUploadedFile(settings.uploaded_file ?? null);
    setSampleSettings(settings.sampling ?? { ...defaultSampleSettings, interval: 0 });
  };

  // Rebuild the page from the job's whole history (sent first on every
  // connection, so this also restores the page after a reload or a drop).
  const applySnapshot = (snapshot: Record<string, any>) => {
    const summary = snapshot.job ?? {};
    setJob((prev) => ({ ...(prev ?? {}), ...summary }) as JobStatus);
    setRunOutput({ output_dir: summary.output_dir, final_checkpoint: summary.final_checkpoint });
    const points = (snapshot.metrics ?? []) as MetricsPayload[];
    setMetricsHistory(points);
    setMetrics(snapshot.last_metrics ?? null);
    setActiveLayerGrads(snapshot.last_metrics?.layer_grads ?? []);
    setTrajectoryHistory(
      points
        .filter((p) => p.trajectory && typeof p.trajectory.x === "number")
        .map((p) => ({ x: p.trajectory!.x, y: p.trajectory!.y, loss: p.loss }))
    );
    setEvalHistory(snapshot.evals ?? []);
    setSamples(snapshot.samples ?? []);
    setLogs(((snapshot.logs ?? []) as string[]).slice().reverse().slice(0, MAX_LOG_LINES));
    applyRunSettings(snapshot.settings);
  };

  const handleJobEvent = (type: string, payload: any) => {
    if (type === "snapshot") {
      applySnapshot(payload);
      return;
    }
    if (type === "status") {
      setJob((prev) => (prev ? { ...prev, ...payload } : payload));
    }
    if (type === "metrics") {
      const point = payload as MetricsPayload;
      setMetrics(point);
      const { layer_grads: _grads, ...curvePoint } = point;
      setMetricsHistory((prev) => {
        const last = prev[prev.length - 1]?.iter ?? 0;
        return (point.iter ?? 0) > last ? appendThinned(prev, curvePoint) : prev;
      });
      if (point.layer_grads) {
        setActiveLayerGrads(point.layer_grads);
      }
      if (point.trajectory && typeof point.trajectory.x === "number" && typeof point.trajectory.y === "number") {
        const newPoint = { x: point.trajectory.x, y: point.trajectory.y, loss: point.loss };
        setTrajectoryHistory((prev) => [...prev, newPoint].slice(-500));
      }
      setJob((prev) =>
        prev
          ? {
              ...prev,
              iter: point.iter ?? prev.iter,
              max_iters: point.max_iters ?? prev.max_iters,
            }
          : prev
      );
    }
    if (type === "eval") {
      setEvalHistory((prev) => [...prev.slice(-199), payload]);
      const iter = payload.iter ?? "?";
      const train = payload.train_loss?.toFixed?.(4) ?? "-";
      const val = payload.val_loss?.toFixed?.(4) ?? "-";
      setLogs((prev) => [withTimestamp(`Eval @ ${iter}: train ${train}, val ${val}`), ...prev].slice(0, MAX_LOG_LINES));
    }
    if (type === "sample") {
      setSamples((prev) => [...prev, payload as SamplePayload]);
    }
    if (type === "checkpoint") {
      setLogs((prev) => [withTimestamp(`Checkpoint saved at ${payload.iter}`), ...prev].slice(0, MAX_LOG_LINES));
    }
    if (type === "log" && payload?.message) {
      setLogs((prev) => [withTimestamp(payload.message), ...prev].slice(0, MAX_LOG_LINES));
    }
    if (type === "done") {
      setJob((prev) => (prev ? { ...prev, ...payload } : payload));
      setRunOutput({ output_dir: payload.output_dir, final_checkpoint: payload.final_checkpoint });
    }
    if (type === "error") {
      setError(payload?.message || "Supervised fine-tuning error");
    }
  };

  const { status: streamStatus } = useJobStream(ssePath, handleJobEvent);

  // On every visit, find the run if there is one: an SFT run reattaches, a
  // run of another kind blocks starting a new one here.
  useEffect(() => {
    if (isDemo) return;
    let cancelled = false;
    fetchCurrentJob()
      .then((current) => {
        if (cancelled || !current) return;
        if (current.kind === "finetune") {
          setJob(current as unknown as JobStatus);
          setRunOutput({ output_dir: current.output_dir, final_checkpoint: current.final_checkpoint });
        } else if (current.active) {
          setOtherJob(current);
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [isDemo]);


  const isRunning = job?.status === "running";
  const isPaused = job?.status === "paused";
  const isInactive = !job || ["completed", "error", "canceled"].includes(job.status);
  const progress = job && job.max_iters ? Math.min(job.iter / job.max_iters, 1) : 0;
  const elapsedTime = metrics?.elapsed_time;
  const etaSeconds = metrics?.eta_seconds;
  const elapsedDisplay = elapsedTime !== undefined ? formatDuration(elapsedTime) : job ? "Calculating..." : "-";
  const etaDisplay =
    etaSeconds !== undefined && etaSeconds !== null ? formatDuration(etaSeconds) : job ? "Calculating..." : "-";
  const layersCount = checkpointConfig ? Number(checkpointConfig.n_layers || 0) : 0;
  const headsCount = checkpointConfig ? Number(checkpointConfig.n_heads || 0) : 0;
  const maxSampleIndex = Math.max(0, trainingParams.batch_size - 1);
  const maxLayerIndex = Math.max(0, layersCount - 1);
  const maxHeadIndex = Math.max(0, headsCount - 1);

  const createJob = async () => {
    setError(null);
    setIsCreating(true);
    try {
      if (!selectedCheckpoint) {
        throw new Error("Select a checkpoint before starting.");
      }
      const payload = {
        checkpoint_id: selectedCheckpoint,
        max_length: maxLength,
        use_lora: method === "lora",
        ...loraConfig,
        training: trainingParams,
        auto_start: autoStart,
        mask_prompt: true,
        dataset,
        sampling: sampleSettings,
      };
      const form = makeFormData(payload, dataFile || undefined, "data_file");
      const data = await fetchJson<JobStatus>("/api/finetune/jobs", {
        method: "POST",
        body: form,
      });
      setOtherJob(null);
      setRunOutput(null);
      setJob(data);
      setMetrics(null);
      setLogs([]);
      setMetricsHistory([]);
      setEvalHistory([]);
      setSamples([]);
      setInspectData(null);
      setAttention([]);
      setActiveLayerGrads([]);
      setTrajectoryHistory([]);
    } catch (err) {
      setError(readApiError(err));
      fetchCurrentJob()
        .then((current) => setOtherJob(current && current.kind !== "finetune" && current.active ? current : null))
        .catch(() => {});
    } finally {
      setIsCreating(false);
    }
  };

  const stepJob = async () => {
    if (!job) return;
    setError(null);
    try {
      await fetchJson(`/api/finetune/jobs/${job.job_id}/step`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ include_batch: false }),
      });
    } catch (err) {
      setError(readApiError(err));
    }
  };

  const pauseJob = async () => {
    if (!job) return;
    await fetchJson(`/api/finetune/jobs/${job.job_id}/pause`, { method: "POST" });
  };

  const resumeJob = async () => {
    if (!job) return;
    await fetchJson(`/api/finetune/jobs/${job.job_id}/resume`, { method: "POST" });
  };

  const handlePrimaryAction = async () => {
    if (!job || isInactive) {
      await createJob();
      return;
    }
    if (job.status === "running") {
      await pauseJob();
      return;
    }
    await resumeJob();
  };

  const resetJob = async () => {
    // Stop the run on the server (ending its training thread and freeing the
    // model), or clear a finished run so it is no longer shown.
    if (job) {
      try {
        await stopJob(job.job_id);
      } catch {
        // Ignore stop errors - we're resetting anyway
      }
    }

    // Reset all training state
    setJob(null);
    setRunOutput(null);
    setRunUploadedFile(null);
    setMetrics(null);
    setMetricsHistory([]);
    setEvalHistory([]);
    setSamples([]);
    setLogs([]);
    setInspectData(null);
    setAttention([]);
    setError(null);
    setIsCreating(false);
    setInspectSample(0);
    setAttnLayer(0);
    setAttnHead(0);
    setActiveLayerGrads([]);
    setTrajectoryHistory([]);
  };

  const loadSnippets = async () => {
    setError(null);
    try {
      const data = await fetchJson<{ snippets: CodeSnippet[] }>("/api/docs/finetuning-code", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ use_lora: method === "lora" }),
      });
      setSnippets(data.snippets);
    } catch (err) {
      setError(readApiError(err));
    }
  };

  const inspectBatch = async (sampleIndex?: number, silent = false) => {
    if (!job) return;
    if (!silent) {
      setError(null);
    }
    try {
      const index = sampleIndex ?? inspectSample;
      const data = await fetchJson<{
        token_labels: string[];
        prompt_tokens: string[];
        response_tokens: string[];
      }>(`/api/finetune/jobs/${job.job_id}/inspect`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sample_index: index,
          max_tokens: inspectMaxTokens,
        }),
      });
      setInspectData(data);
      setAttention([]);
    } catch (err) {
      setError(readApiError(err));
    }
  };

  const loadAttention = async (sampleIndex?: number, silent = false) => {
    if (!job) return;
    if (!silent) {
      setError(null);
    }
    try {
      const index = isRunning ? 0 : sampleIndex ?? inspectSample;
      const data = await fetchJson<{ attention: number[][] }>(
        `/api/finetune/jobs/${job.job_id}/attention`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            sample_index: index,
            max_tokens: inspectMaxTokens,
            layer: attnLayer,
            head: attnHead,
          }),
        }
      );
      setAttention(data.attention);
    } catch (err) {
      setError(readApiError(err));
    }
  };

  const refreshInspect = async (sampleIndex?: number, silent = false) => {
    await inspectBatch(sampleIndex, silent);
    await loadAttention(sampleIndex, silent);
  };

  const handleSampleChange = (value: number) => {
    setInspectSample(value);
    if (!job || isRunning) {
      return;
    }
    refreshInspect(value);
  };

  useEffect(() => {
    if (inspectSample > maxSampleIndex) {
      setInspectSample(maxSampleIndex);
    }
  }, [inspectSample, maxSampleIndex]);

  useEffect(() => {
    let active = true;
    setSnippetsLoading(true);
    const timeout = setTimeout(() => {
      loadSnippets().finally(() => {
        if (active) {
          setSnippetsLoading(false);
        }
      });
    }, 400);
    return () => {
      active = false;
      clearTimeout(timeout);
    };
  }, [method]);

  useEffect(() => {
    if (job?.status === "running") {
      setInspectSample(0);
    }
  }, [job?.status]);

  useEffect(() => {
    if (!job || job.status !== "running") {
      return;
    }
    if (!metrics) {
      return;
    }
    const now = Date.now();
    if (now - inspectThrottleRef.current < 1000) {
      return;
    }
    inspectThrottleRef.current = now;
    refreshInspect(0, true);
  }, [metrics, job]);

  useEffect(() => {
    if (!job || isRunning || !inspectData) {
      return;
    }
    loadAttention(undefined, true);
  }, [attnLayer, attnHead, job, isRunning, inspectData]);

  return (
    <div className="page-with-nav">
      <SideNav
        sections={finetuneSections}
        activeId={activeSection}
        onNavigate={setActiveSection}
        ariaLabel="Supervised fine-tuning sections"
      />
      <div className="page-content">
        {job && (
          <p className="run-note">
            These settings are locked: they show what this run is training with. Press Stop / Reset in Train
            to change them.
            {runUploadedFile && (
              <>
                {" "}
                The run uses an uploaded file ({runUploadedFile}), which can&apos;t be shown again here.
              </>
            )}
          </p>
        )}
        <fieldset className="settings-lock" disabled={Boolean(job)}>
        <section id="checkpoint" className="section scroll-section">
        <div className="section-title">
          <h2>Select Model</h2>
          <p>Pick a pre-trained checkpoint for supervised fine-tuning.</p>
        </div>
        <div className="card">
          <select
            value={selectedCheckpoint}
            onChange={(event) => setSelectedCheckpoint(event.target.value)}
          >
            <option value="">Select checkpoint</option>
            {availableCheckpoints.map((ckpt) => (
              <option key={ckpt.id} value={ckpt.id}>
                {formatCheckpointTimestamp(new Date(ckpt.mtime * 1000))} · {ckpt.name}
              </option>
            ))}
          </select>
          {checkpointConfig && (
            <ModelConfigSummary
              config={checkpointConfig}
              summaryItems={[
                { label: "d_model", value: checkpointConfig.d_model || "-" },
                { label: "n_layers", value: checkpointConfig.n_layers || "-" },
                { label: "n_heads", value: checkpointConfig.n_heads || "-" },
              ]}
            />
          )}
        </div>
      </section>

      <section id="method" className="section scroll-section">
        <div className="section-title">
          <h2>Method</h2>
          <p>Full parameter or LoRA.</p>
        </div>
        <div className="card">
          <div className="inline-row">
            <button
              className={method === "full" ? "primary" : "secondary"}
              onClick={() => setMethod("full")}
            >
              Full Parameter
            </button>
            <button
              className={method === "lora" ? "primary" : "secondary"}
              onClick={() => setMethod("lora")}
            >
              LoRA
            </button>
          </div>

          {method === "lora" && (
            <div className="grid-3" style={{ marginTop: 16 }}>
              <div>
                <label>Rank</label>
                <input
                  type="number"
                  value={loraConfig.lora_rank}
                  onChange={(event) =>
                    setLoraConfig((prev) => ({ ...prev, lora_rank: Number(event.target.value) }))
                  }
                />
              </div>
              <div>
                <label>Alpha</label>
                <input
                  type="number"
                  value={loraConfig.lora_alpha}
                  onChange={(event) =>
                    setLoraConfig((prev) => ({ ...prev, lora_alpha: Number(event.target.value) }))
                  }
                />
              </div>
              <div>
                <label>Dropout</label>
                <input
                  type="number"
                  step="0.01"
                  value={loraConfig.lora_dropout}
                  onChange={(event) =>
                    setLoraConfig((prev) => ({ ...prev, lora_dropout: Number(event.target.value) }))
                  }
                />
              </div>
              <div>
                <label>Target Modules</label>
                <select
                  value={loraConfig.lora_target_modules}
                  onChange={(event) =>
                    setLoraConfig((prev) => ({ ...prev, lora_target_modules: event.target.value }))
                  }
                >
                  <option value="all">all</option>
                  <option value="attention">attention</option>
                  <option value="mlp">mlp</option>
                </select>
              </div>
            </div>
          )}
          {method === "lora" && (
            <div style={{ marginTop: 12 }} className="badge">
              LoRA enabled · rank {loraConfig.lora_rank} · alpha {loraConfig.lora_alpha}
            </div>
          )}
        </div>
      </section>

      <section id="training-data" className="section scroll-section">
        <div className="section-title">
          <h2>Training Data</h2>
          <p>Upload a CSV or use one of the bundled datasets.</p>
        </div>
        <div className="card">
          <div className="inline-row" style={{ marginBottom: 12 }}>
            <button
              className={dataset === "default" ? "primary" : "secondary"}
              onClick={() => setDataset("default")}
            >
              General Q&amp;A
            </button>
            <button
              className={dataset === "arithmetic" ? "primary" : "secondary"}
              onClick={() => {
                setDataset("arithmetic");
                // A small model needs a much higher learning rate and bigger
                // batches than the defaults to learn addition in a few minutes.
                // Max Length is set from the tokenizer, above.
                setTrainingParams((prev) => ({
                  ...prev,
                  batch_size: 32,
                  epochs: 1,
                  max_steps_per_epoch: 3000,
                  learning_rate: 0.0003,
                  eval_interval: 500,
                  eval_iters: 10,
                  save_interval: 500,
                }));
              }}
            >
              Arithmetic (for RL)
            </button>
          </div>
          {dataset === "arithmetic" && !dataFile && (
            <p>
              20,000 addition problems with 1- to 3-digit numbers, each answered as{" "}
              <code>&lt;answer&gt;7 7&lt;/answer&gt;</code>. Numbers are written one digit at a time so each
              digit gets its own token. This teaches the format the <b>RL</b> tab rewards.
              Choosing it also sets the hyperparameters below to values that work (batch 32, learning rate 3e-4,
              3,000 steps), sets Max Length to fit the longest problem and its answer
              {sftLimit ? ` (${sftLimit.needed} tokens with this tokenizer, so ${sftLimit.suggested})` : ""}, and
              saves a checkpoint every 500 steps. Accuracy usually jumps between steps 2,000 and
              3,000, so an intermediate checkpoint leaves RL more room to improve. Needs a checkpoint whose
              tokenizer can write the arithmetic prompt: the GPT-2 (tiktoken) tokenizer, or a character tokenizer
              pre-trained with <b>Symbols for sums</b> ticked.
            </p>
          )}
          {dataset === "arithmetic" && !dataFile && arithmeticLengths?.problem && (
            <p className="run-note is-warning">{arithmeticLengths.problem}</p>
          )}
          {maxLengthTooShort && <MaxLengthWarning maxLength={maxLength} needed={sftLimit!.needed} />}
          <input
            type="file"
            accept=".csv"
            onChange={(event) => setDataFile(event.target.files?.[0] || null)}
          />
          {csvPreview.length > 0 && (
            <div style={{ marginTop: 16 }}>
              <table className="table">
                <thead>
                  <tr>
                    {csvHeaders.map((header, idx) => (
                      <th key={`${header}-${idx}`}>{header}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {csvPreview.map((row, rowIdx) => (
                    <tr key={`row-${rowIdx}`}>
                      {row.map((cell, cellIdx) => (
                        <td key={`cell-${rowIdx}-${cellIdx}`}>{cell}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </section>

      <section id="hyperparameters" className="section scroll-section">
        <div className="section-title">
          <h2>Hyperparameters</h2>
          <p>Optimize supervised fine-tuning.</p>
        </div>
        <div className="card">
          <details className="expander">
            <summary>Core Settings</summary>
            <div className="expander-content">
              <div className="grid-3">
                <div>
                  <label>Batch Size</label>
                  <input
                    type="number"
                    value={trainingParams.batch_size}
                    onChange={(event) =>
                      setTrainingParams((prev) => ({ ...prev, batch_size: Number(event.target.value) }))
                    }
                  />
                </div>
                <div>
                  <label>Epochs</label>
                  <input
                    type="number"
                    value={trainingParams.epochs}
                    onChange={(event) =>
                      setTrainingParams((prev) => ({ ...prev, epochs: Number(event.target.value) }))
                    }
                  />
                </div>
                <div>
                  <label>Max Steps/Epoch</label>
                  <input
                    type="number"
                    value={trainingParams.max_steps_per_epoch}
                    onChange={(event) =>
                      setTrainingParams((prev) => ({ ...prev, max_steps_per_epoch: Number(event.target.value) }))
                    }
                  />
                </div>
                <div>
                  <label>Max Length</label>
                  <input
                    type="number"
                    value={maxLength}
                    onChange={(event) => setMaxLength(Number(event.target.value))}
                  />
                  {maxLengthTooShort && <MaxLengthWarning maxLength={maxLength} needed={sftLimit!.needed} />}
                </div>
              </div>
            </div>
          </details>

          <details className="expander">
            <summary>Optimization</summary>
            <div className="expander-content">
              <div className="grid-3">
                <div>
                  <label>Learning Rate</label>
                  <input
                    type="number"
                    step="0.000001"
                    value={trainingParams.learning_rate}
                    onChange={(event) =>
                      setTrainingParams((prev) => ({ ...prev, learning_rate: Number(event.target.value) }))
                    }
                  />
                </div>
                <div>
                  <label>Weight Decay</label>
                  <input
                    type="number"
                    step="0.0001"
                    value={trainingParams.weight_decay}
                    onChange={(event) =>
                      setTrainingParams((prev) => ({ ...prev, weight_decay: Number(event.target.value) }))
                    }
                  />
                </div>
              </div>
            </div>
          </details>

          <details className="expander">
            <summary>Evaluation & Checkpointing</summary>
            <div className="expander-content">
              <div className="grid-3">
                <div>
                  <label>Eval Interval</label>
                  <input
                    type="number"
                    value={trainingParams.eval_interval}
                    onChange={(event) =>
                      setTrainingParams((prev) => ({ ...prev, eval_interval: Number(event.target.value) }))
                    }
                  />
                </div>
                <div>
                  <label>Save Interval</label>
                  <input
                    type="number"
                    value={trainingParams.save_interval}
                    onChange={(event) =>
                      setTrainingParams((prev) => ({ ...prev, save_interval: Number(event.target.value) }))
                    }
                  />
                </div>
                <div>
                  <label>Auto Start</label>
                  <select value={autoStart ? "yes" : "no"} onChange={(event) => setAutoStart(event.target.value === "yes")}>
                    <option value="yes">Yes</option>
                    <option value="no">No</option>
                  </select>
                </div>
              </div>
            </div>
          </details>
          <div className="grid-3" style={{ marginTop: 16 }}>
            <StatCard label="Batch Size" value={trainingParams.batch_size} />
            <StatCard label="Learning Rate" value={trainingParams.learning_rate} />
            <StatCard label="Max Length" value={maxLength} />
          </div>
        </div>
      </section>

      </fieldset>

      <section id="understand" className="section scroll-section">
        <div className="section-title">
          <h2>Understand</h2>
          <p>Masked loss and optional LoRA math.</p>
        </div>
        <div className="card">
          <details className="expander">
            <summary>Equations</summary>
            <div className="expander-content">
              <MarkdownBlock content={finetuneEquations} />
              {method === "lora" && <MarkdownBlock content={loraEquations} />}
            </div>
          </details>
          <details className="expander">
            <summary>Code Snippets</summary>
            <div className="expander-content">
              {snippetsLoading ? (
                <p>Loading code snippets...</p>
              ) : snippets.length === 0 ? (
                <p>No snippets available yet.</p>
              ) : (
                snippets.map((snippet) => <CodePanel key={snippet.title} snippet={snippet} />)
              )}
            </div>
          </details>
        </div>
      </section>

      <section id="train" className="section scroll-section">
        <div className="section-title">
          <h2>Train</h2>
          <p>Train your model.</p>
        </div>
        <TrainingControls
          job={job}
          isRunning={isRunning}
          isPaused={isPaused}
          isCreating={isCreating}
          disabled={isDemo || (!job && Boolean(otherJob))}
          disabledReason={
            isDemo
              ? "Demo mode: supervised fine-tuning disabled."
              : !job && otherJob
              ? `${JOB_KIND_LABELS[otherJob.kind]} is using the machine (${describeJobProgress(otherJob)}). Stop it on its page before starting supervised fine-tuning.`
              : undefined
          }
          progress={progress}
          startLabel="Start Supervised Fine-Tuning"
          error={error}
          onPrimary={handlePrimaryAction}
          onStep={stepJob}
          onReset={resetJob}
        />
        {streamStatus === "reconnecting" && (
          <p className="run-note is-warning">Lost the connection to the server. Reconnecting…</p>
        )}
        {job?.status === "completed" && (
          <p className="run-note">
            Supervised fine-tuning complete.{" "}
            {runOutput?.final_checkpoint
              ? `The final checkpoint is saved to ${runOutput.final_checkpoint}.`
              : runOutput?.output_dir
              ? `Checkpoints are saved in ${runOutput.output_dir}.`
              : ""}{" "}
            Press Stop / Reset to set up a new run.
          </p>
        )}
        {job?.status === "error" && (
          <p className="run-note is-warning">Training stopped with an error. Press Stop / Reset to start again.</p>
        )}
      </section>

      <section id="metrics" className="section scroll-section">
        <div className="section-title">
          <h2>Live Metrics</h2>
          <p>Loss and gradients.</p>
        </div>
        <div className="card">
          <div className="grid-3" style={{ marginBottom: 12 }}>
            <StatCard label="Progress" value={`${(progress * 100).toFixed(1)}%`} />
            <StatCard label="Elapsed" value={elapsedDisplay} />
            <StatCard label="ETA" value={etaDisplay} />
          </div>
          <div className="grid-3" style={{ marginBottom: 12 }}>
            <StatCard label="Loss" value={metrics?.loss?.toFixed?.(4) || "-"} />
            <StatCard label="Running Loss" value={metrics?.running_loss?.toFixed?.(4) || "-"} />
            <StatCard label="Grad Norm" value={metrics?.grad_norm?.toFixed?.(4) || "-"} />
          </div>
          <LineChart
            data={metricsHistory.map((row) => ({
              iter: row.iter ?? 0,
              loss: row.loss ?? 0,
              running_loss: row.running_loss ?? 0,
            }))}
            xKey="iter"
            yDomain={undefined} // Auto-scale
            lines={[
              { dataKey: "loss", name: "Loss", color: "var(--accent)" },
              { dataKey: "running_loss", name: "Running Loss", color: "var(--accent-2)" },
            ]}
          />
        </div>
      </section>

      <section id="samples" className="section scroll-section">
        <div className="section-title">
          <h2>Samples</h2>
          <p>What the model writes as it learns.</p>
        </div>
        <SamplesPanel
          jobKind="finetune"
          job={job}
          samples={samples}
          settings={sampleSettings}
          onSettingsChange={setSampleSettings}
          disabled={isDemo}
          promptPlaceholder={dataFile ? "The first question in your file" : datasetPrompt}
          note={
            dataset === "arithmetic" && !dataFile ? (
              <p style={{ color: "var(--ink-2)", marginBottom: 0 }}>
                Leave the prompt empty to use a problem that training never sees. Each sample is marked right or wrong,
                and each also scores the model on unseen problems, 32 with 2-digit numbers (the size the RL demo uses)
                and 32 with 3-digit numbers, answering each once with its likeliest tokens: <b>format</b> counts answers
                inside <code>&lt;answer&gt;</code> tags, <b>correct</b> counts right sums. RL needs a model that gets
                some of the 2-digit ones right.
              </p>
            ) : null
          }
          renderExtras={(sample) => <ArithmeticSampleExtras sample={sample} />}
          onError={setError}
        />
      </section>

      <section id="dynamics" className="section scroll-section">
        <div className="section-title">
            <h2>Dynamics</h2>
            <p>Visualize gradient norms and optimization trajectory.</p>
        </div>
        <div className="card">
            <div className="grid-2">
                <div>
                     <div className="row-label" style={{ marginBottom: 8 }}>
                        <span className="row-label-title">Gradient Norms per Layer</span>
                    </div>
                    {activeLayerGrads.length > 0 ? (
                        <GradientChart data={activeLayerGrads} />
                    ) : (
                        <div style={{ padding: 20, textAlign: "center", opacity: 0.6 }}>
                            Start training to see gradients
                        </div>
                    )}
                </div>
                  <div>
                  <div className="row-label" style={{ marginBottom: 8 }}>
                      <span className="row-label-title">Loss Landscape in 3D (Loss on Z-axis)</span>
                  </div>
                    <LossLandscape3D data={trajectoryHistory.filter(t => t.loss !== undefined).map(t => ({ x: t.x, y: t.y, loss: t.loss! }))} />
                </div>
            </div>
            
            <div style={{ marginTop: 20, borderTop: "1px solid var(--stroke-subtle)", paddingTop: 16 }}>
                <details>
                    <summary style={{ cursor: "pointer", color: "var(--ink-2)", fontSize: "0.9rem" }}>
                        What am I looking at?
                    </summary>
                    <div style={{ marginTop: 12, fontSize: "0.9rem", color: "var(--ink-1)", lineHeight: 1.6 }}>
                        <p style={{ marginBottom: 8 }}><strong>Gradient Norms per Layer:</strong> This shows the magnitude (L2 norm) of the gradients for each part of the model. It tells you "how hard" each layer is trying to change.</p>
                         <ul style={{ paddingLeft: 20, marginBottom: 16 }}>
                              <li>During Finetuning, these gradients are typically smaller than in pretraining.</li>
                              <li>If you use LoRA, only the LoRA adapter layers will show significant gradients.</li>
                        </ul>
                        
                        <p style={{ marginBottom: 8 }}><strong>Loss Landscape Trajectory:</strong> We visualize the optimization path by projecting the high-dimensional weight updates onto a 3D space.</p>
                        <ul style={{ paddingLeft: 20 }}>
                              <li><strong>X & Y:</strong> Random projection of current weights.</li>
                              <li><strong>Z:</strong> Trianing Loss.</li>
                              <li>This helps you see if the model is finding a "valley" or getting stuck in a plateau.</li>
                        </ul>
                    </div>
                </details>
            </div>
        </div>
      </section>

      <section id="inspect-batch" className="section scroll-section">
        <div className="section-title">
          <h2>Inspect Batch</h2>
          <p>Prompt vs response tokens and attention patterns.</p>
        </div>
        <div className="card">
          <RangeSlider
            label="Sample"
            min={0}
            max={maxSampleIndex}
            value={inspectSample}
            onChange={handleSampleChange}
            disabled={!job || isRunning}
            style={{ marginBottom: 12 }}
          />
          {isRunning && <p>Live batch inspection updates while training is running.</p>}

          {inspectData ? (
            <div className="grid-2">
              <div>
                <label>Prompt Tokens</label>
                <div className="card" style={{ boxShadow: "none", background: "var(--card-muted)" }}>
                  <TokenSegments tokens={inspectData.prompt_tokens} tone="prompt" />
                </div>
              </div>
              <div>
                <label>Response Tokens</label>
                <div className="card" style={{ boxShadow: "none", background: "var(--card-muted)" }}>
                  <TokenSegments tokens={inspectData.response_tokens} tone="response" />
                </div>
              </div>
            </div>
          ) : (
            <p>Select a sample to inspect prompt/response tokens.</p>
          )}

          <div style={{ marginTop: 16 }}>
            <div className="grid-2">
              <RangeSlider
                label="Layer"
                min={0}
                max={maxLayerIndex}
                value={attnLayer}
                onChange={setAttnLayer}
                disabled={!job || isRunning || maxLayerIndex === 0}
              />
              <RangeSlider
                label="Head"
                min={0}
                max={maxHeadIndex}
                value={attnHead}
                onChange={setAttnHead}
                disabled={!job || isRunning || maxHeadIndex === 0}
              />
            </div>
            <Heatmap matrix={attention} labels={inspectData?.token_labels || []} />
          </div>
        </div>
      </section>

      <section id="eval-history" className="section scroll-section">
        <div className="section-title">
          <h2>Eval History</h2>
          <p>Train vs validation loss.</p>
        </div>
        <div className="card">
          <LineChart
            data={evalHistory.map((row) => ({
              iter: row.iter || 0,
              train: row.train_loss || 0,
              val: row.val_loss || 0,
            }))}
            xKey="iter"
            lines={[
              { dataKey: "train", name: "Train Loss", color: "var(--accent)" },
              { dataKey: "val", name: "Val Loss", color: "#fbbf24" },
            ]}
          />
        </div>
      </section>

      <section id="logs" className="section scroll-section">
        <div className="section-title">
          <h2>Logs</h2>
          <p>Checkpoint events.</p>
        </div>
        <div className="card">
          <LogBox logs={logs} />
        </div>
      </section>
      </div>
    </div>
  );
}

function MaxLengthWarning({ maxLength, needed }: { maxLength: number; needed: number }) {
  return (
    <p className="run-note is-warning" role="alert">
      Max Length {maxLength} is too short. With this tokenizer the longest problem and its answer take {needed}{" "}
      tokens, so training would cut the end off those answers and the model would never see a closing tag. Use at
      least {needed}.
    </p>
  );
}

// 1234 -> "1 2 3 4", as the arithmetic prompts write numbers.
const spell = (n: number) => (n < 0 ? "-" : "") + String(Math.abs(n)).split("").join(" ");

const verdict = (mark: { format_ok: boolean; correct: boolean }, target: number) =>
  mark.correct
    ? "✓ Right"
    : mark.format_ok
    ? `✗ Wrong: the answer is ${spell(target)}`
    : `✗ No <answer> tags: the answer is ${spell(target)}`;

/**
 * The scores and right/wrong marks that arithmetic samples carry; nothing for
 * other datasets. Each score is labelled with the size of number it counts:
 * 2-digit sums, as in the RL demo, first and largest, then 3-digit sums, which
 * small models find much harder. The scores count each problem's likeliest answer, so the
 * likeliest answer to the shown question is printed too, and it always agrees
 * with the score. The sample beneath is drawn at temperature 0.8, so it can
 * differ, and is marked on its own.
 */
function ArithmeticSampleExtras({ sample }: { sample: SamplePayload }) {
  const { scores, answer, likeliest } = sample;
  if (!scores && !answer) return null;
  return (
    <div style={{ marginBottom: 12 }}>
      {scores?.map((score, i) => (
        <div
          key={score.digits}
          style={{
            fontSize: i === 0 ? "1.6rem" : "1.2rem",
            fontWeight: i === 0 ? 700 : 600,
            color: i === 0 ? undefined : "var(--ink-2)",
            fontVariantNumeric: "tabular-nums",
          }}
          title={`${score.total} problems training never sees, each answered once`}
        >
          {score.digits}-digit sums: format {score.format}/{score.total} · correct {score.correct}/{score.total}
        </div>
      ))}
      {answer && likeliest && (
        <div
          style={{ fontSize: "1.2rem", fontWeight: 600, marginTop: 4, color: likeliest.correct ? "#4ade80" : "#f87171" }}
        >
          Likeliest answer: <code>{likeliest.text || "(nothing)"}</code> · {verdict(likeliest, answer.target)}
        </div>
      )}
      {answer && (
        <div
          style={
            likeliest
              ? { color: "var(--ink-2)", marginTop: 4 }
              : { fontSize: "1.2rem", fontWeight: 600, marginTop: 4, color: answer.correct ? "#4ade80" : "#f87171" }
          }
        >
          {likeliest ? `Sampled at temperature 0.8, below: ${verdict(answer, answer.target)}` : verdict(answer, answer.target)}
        </div>
      )}
    </div>
  );
}
