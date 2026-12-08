import { act, fireEvent, render, screen } from "@testing-library/react";

import SampleTimeline, { SamplePayload } from "../../components/SampleTimeline";

const sample = (iter: number, elapsed: number, text: string): SamplePayload => ({
  iter,
  elapsed_time: elapsed,
  on_demand: false,
  prompt: "It was",
  text,
});

const three = [sample(0, 0, " zqx"), sample(250, 42, " a dog"), sample(500, 80, " a cold day")];

// Only the current sample is visible; the others stay in the page, hidden, to
// keep the box the same height.
const visibleText = () =>
  Array.from(document.querySelectorAll('[aria-hidden="false"]')).map((n) => n.textContent);

describe("SampleTimeline", () => {
  it("follows the newest sample while live", () => {
    const { rerender } = render(<SampleTimeline samples={three.slice(0, 2)} />);
    expect(screen.getByText("step 250 · 42 s")).toBeInTheDocument();
    rerender(<SampleTimeline samples={three} />);
    expect(screen.getByText("step 500 · 1 min 20 s")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "● Live" })).toHaveAttribute("aria-pressed", "true");
  });

  it("stays on an earlier sample after moving back, until Go live", () => {
    const { rerender } = render(<SampleTimeline samples={three.slice(0, 2)} />);
    fireEvent.click(screen.getByRole("button", { name: "Earlier sample" }));
    expect(screen.getByText("step 0 · before training")).toBeInTheDocument();
    expect(visibleText()).toEqual(["It was zqx"]);

    // A new sample arrives, but the view stays where it was put.
    rerender(<SampleTimeline samples={three} />);
    expect(screen.getByText("step 0 · before training")).toBeInTheDocument();
    expect(screen.getByText("1 of 3")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Go live" }));
    expect(screen.getByText("step 500 · 1 min 20 s")).toBeInTheDocument();
  });

  it("moves with the slider", () => {
    render(<SampleTimeline samples={three} />);
    fireEvent.change(screen.getByRole("slider", { name: "Move through training" }), {
      target: { value: "1" },
    });
    expect(screen.getByText("step 250 · 42 s")).toBeInTheDocument();
    expect(visibleText()).toEqual(["It was a dog"]);
  });

  it("replays every sample from the first, then goes live", () => {
    vi.useFakeTimers();
    try {
      render(<SampleTimeline samples={three} />);
      fireEvent.click(screen.getByRole("button", { name: "Replay" }));
      expect(screen.getByText("step 0 · before training")).toBeInTheDocument();
      act(() => {
        vi.advanceTimersByTime(1500);
      });
      expect(screen.getByText("step 250 · 42 s")).toBeInTheDocument();
      act(() => {
        vi.advanceTimersByTime(1500);
      });
      expect(screen.getByText("step 500 · 1 min 20 s")).toBeInTheDocument();
      expect(screen.getByRole("button", { name: "● Live" })).toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });
});
