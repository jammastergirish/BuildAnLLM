export function formatDuration(seconds?: number | null): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) {
    return "-";
  }
  const total = Math.max(0, Math.floor(seconds));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  if (hours > 0) {
    return `${hours}h ${minutes}m ${secs}s`;
  }
  if (minutes > 0) {
    return `${minutes}m ${secs}s`;
  }
  return `${secs}s`;
}

export function formatTimestamp(date: Date = new Date()): string {
  const year = String(date.getFullYear()).slice(-2);
  const month = String(date.getMonth() + 1).padStart(2, "0");
  const day = String(date.getDate()).padStart(2, "0");
  const hours = String(date.getHours()).padStart(2, "0");
  const minutes = String(date.getMinutes()).padStart(2, "0");
  const seconds = String(date.getSeconds()).padStart(2, "0");
  return `${year}${month}${day} ${hours}:${minutes}:${seconds}`;
}

export function formatCheckpointTimestamp(date: Date): string {
  const year = String(date.getFullYear());
  const month = String(date.getMonth() + 1).padStart(2, "0");
  const day = String(date.getDate()).padStart(2, "0");
  const hours = String(date.getHours()).padStart(2, "0");
  const minutes = String(date.getMinutes()).padStart(2, "0");
  const seconds = String(date.getSeconds()).padStart(2, "0");
  return `${year}${month}${day} ${hours}:${minutes}:${seconds}`;
}

/** "step 1,000 · 3 min 5 s": how a live sample is labelled for an audience. */
export function formatSampleLabel(step: number, elapsedSeconds: number): string {
  const stepText = `step ${step.toLocaleString("en-US")}`;
  if (step === 0) {
    return `${stepText} · before training`;
  }
  // Minutes and seconds, so samples a few seconds apart don't share a label.
  // Past an hour, seconds stop mattering and hours and minutes are shown.
  const seconds = Math.max(0, Math.round(elapsedSeconds));
  let elapsed: string;
  if (seconds < 60) {
    elapsed = `${seconds} s`;
  } else if (seconds < 3600) {
    elapsed = `${Math.floor(seconds / 60)} min ${seconds % 60} s`;
  } else {
    const hours = Math.floor(seconds / 3600);
    const minutes = Math.floor((seconds % 3600) / 60);
    elapsed = `${hours} h ${minutes} min`;
  }
  return `${stepText} · ${elapsed}`;
}
