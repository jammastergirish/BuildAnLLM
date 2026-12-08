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

/** "step 1,000 · 3 min": how a live sample is labelled for an audience. */
export function formatSampleLabel(step: number, elapsedSeconds: number): string {
  const stepText = `step ${step.toLocaleString("en-US")}`;
  if (step === 0) {
    return `${stepText} · before training`;
  }
  const seconds = Math.max(0, Math.round(elapsedSeconds));
  let elapsed: string;
  if (seconds < 60) {
    elapsed = `${seconds} s`;
  } else if (seconds < 3600) {
    elapsed = `${Math.round(seconds / 60)} min`;
  } else {
    const hours = Math.floor(seconds / 3600);
    const minutes = Math.round((seconds % 3600) / 60);
    elapsed = minutes > 0 ? `${hours} h ${minutes} min` : `${hours} h`;
  }
  return `${stepText} · ${elapsed}`;
}
