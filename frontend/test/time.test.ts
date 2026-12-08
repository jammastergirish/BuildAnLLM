import {
  formatCheckpointTimestamp,
  formatDuration,
  formatSampleLabel,
  formatTimestamp,
} from "../lib/time";

describe("time helpers", () => {
  it("labels live samples with step and elapsed time", () => {
    expect(formatSampleLabel(0, 0)).toBe("step 0 · before training");
    expect(formatSampleLabel(250, 42)).toBe("step 250 · 42 s");
    expect(formatSampleLabel(1000, 180)).toBe("step 1,000 · 3 min 0 s");
    expect(formatSampleLabel(1000, 65)).toBe("step 1,000 · 1 min 5 s");
    expect(formatSampleLabel(1250, 80)).toBe("step 1,250 · 1 min 20 s");
    expect(formatSampleLabel(12500, 3600)).toBe("step 12,500 · 1 h 0 min");
    expect(formatSampleLabel(20000, 5430)).toBe("step 20,000 · 1 h 30 min");
  });

  it("formats duration across thresholds", () => {
    expect(formatDuration()).toBe("-");
    expect(formatDuration(NaN)).toBe("-");
    expect(formatDuration(0)).toBe("0s");
    expect(formatDuration(59)).toBe("59s");
    expect(formatDuration(60)).toBe("1m 0s");
    expect(formatDuration(3600)).toBe("1h 0m 0s");
  });

  it("formats timestamps with expected layout", () => {
    const date = new Date(2024, 0, 2, 3, 4, 5);
    expect(formatTimestamp(date)).toBe("240102 03:04:05");
    expect(formatCheckpointTimestamp(date)).toBe("20240102 03:04:05");
  });
});
