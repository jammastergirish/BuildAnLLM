import type { Mock } from "vitest";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";

import RLPage from "../../app/rl/page";
import type { ArithmeticLengths } from "../../lib/arithmetic";
import { fetchJson } from "../../lib/api";
import { useDemoMode } from "../../lib/demo";
import { CHARACTER_LENGTHS, TIKTOKEN_LENGTHS } from "../fixtures/arithmetic";

// Keep the page's event handler, so a test can play the job's events into it.
let streamPath: string | undefined;
let streamHandler: ((type: string, payload: any) => void) | null = null;
vi.mock("../../lib/useJobStream", () => ({
  useJobStream: (path: string | undefined, onEvent: (type: string, payload: any) => void) => {
    streamPath = path;
    streamHandler = onEvent;
    return { status: "idle" };
  },
}));
vi.mock("../../lib/useScrollSpy", () => ({
  useScrollSpy: () => ({ activeSection: "", setActiveSection: vi.fn() }),
}));
vi.mock("../../components/LineChart", () => ({
  default: ({ lines, referenceLines = [] }: { lines: { name: string }[]; referenceLines?: { x: number; label: string }[] }) => (
    <div data-testid="linechart">
      {lines.map((l) => l.name).join("|")}
      {referenceLines.map((r) => ` [line at ${r.x}: ${r.label}]`).join("")}
    </div>
  ),
}));
vi.mock("../../components/MarkdownBlock", () => ({ default: () => <div /> }));
vi.mock("../../lib/api", async () => {
  const actual = await vi.importActual<typeof import("../../lib/api")>("../../lib/api");
  return { ...actual, fetchJson: vi.fn() };
});
vi.mock("../../lib/demo", async () => {
  const actual = await vi.importActual<typeof import("../../lib/demo")>("../../lib/demo");
  return { ...actual, useDemoMode: vi.fn() };
});

const fetchJsonMock = vi.mocked(fetchJson) as unknown as Mock<(path: string, init?: RequestInit) => Promise<any>>;
const CKPT = "checkpoints/run/sft/final_model.pt";
const SESSION = {
  session_id: "rl-1", tokenizer_type: "character", param_count_m: 0.1, cfg: { n_layers: 2 },
  is_finetuned: true, example_prompt: "Q: What is 4 2 + 3 5?\nA: ", example_answer: "<answer>7 7</answer>", eval_set_size: 64,
};

function mockServer(lengths: ArithmeticLengths, currentJob: unknown = null) {
  fetchJsonMock.mockImplementation(async (path) => {
    if (path === "/api/checkpoints") {
      return { checkpoints: [{ id: CKPT, name: "final_model.pt", run_id: "run", stage: "sft", mtime: 100, is_finetuned: true }] };
    }
    if (path === `/api/checkpoints/${encodeURIComponent(CKPT)}`) return { cfg: {}, arithmetic: lengths };
    if (path === "/api/jobs/current") return { job: currentJob };
    if (path === "/api/rl/sessions") return SESSION;
    return {};
  });
}

const slider = (label: string) =>
  screen.getByText(label, { selector: "label" }).closest(".slider")!.querySelector("input") as HTMLInputElement;

async function selectCheckpoint() {
  render(<RLPage />);
  await waitFor(() => expect(screen.getByRole("option", { name: /run\/final_model.pt/ })).toBeInTheDocument());
  fireEvent.change(screen.getAllByRole("combobox")[0], { target: { value: CKPT } });
}

// The job's events, as the server sends them.
const job = (iter: number, status = "paused", max_iters = 300) => ({
  job_id: "rl-1", kind: "rl", status, iter, max_iters, created_at: 0,
});
const result = (which: string, held_out: boolean, correct_rate: number, n_problems = 64) => ({
  which, held_out, correct_rate, format_rate: 1, n: n_problems * 4, n_problems,
});
const check = (step: number, digits = 3, n_unseen = 64) => ({
  step,
  settings: { digits, samples: 4, temperature: 1, max_new_tokens: 28 },
  eval_set_size: 64,
  results: [result("ref", true, 0.1, n_unseen), result("policy", true, 0.3, n_unseen), result("ref", false, 0.1), result("policy", false, 0.35)],
});

async function reattach(snapshot: Record<string, unknown>) {
  mockServer(CHARACTER_LENGTHS, { ...job(100), active: true, page: "/rl" });
  render(<RLPage />);
  await waitFor(() => expect(streamPath).toBe("/api/rl/sessions/rl-1/events"));
  act(() => {
    streamHandler!("snapshot", {
      job: job(100),
      session: SESSION,
      settings: { load: { checkpoint_id: CKPT }, round: { digits: 3, group: 8, problems: 8, temperature: 1, max_new_tokens: 28, beta: 0.02, marker: "strict" }, target: 300 },
      metrics: [],
      evals: [],
      ...snapshot,
    });
  });
}

describe("RLPage", () => {
  beforeEach(() => {
    fetchJsonMock.mockReset();
    vi.mocked(useDemoMode).mockReturnValue(false);
    streamPath = undefined;
    streamHandler = null;
  });

  it("fits max new tokens to a character tokenizer: room for answers 4x a right one, refitted when the digits change", async () => {
    mockServer(CHARACTER_LENGTHS);
    await selectCheckpoint();
    // "<answer>1 9 9 8</answer>" is 24 characters; 4x that is 96.
    await waitFor(() => expect(slider("Max new tokens").value).toBe("96"));
    fireEvent.change(slider("Digits per number"), { target: { value: "4" } });
    await waitFor(() => expect(slider("Max new tokens").value).toBe("104"));
    // At 1x, just the answer plus the margin of 4.
    fireEvent.change(slider("Room for answers (× a right answer's length)"), { target: { value: "1" } });
    await waitFor(() => expect(slider("Max new tokens").value).toBe("30"));
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("fits max new tokens to the GPT-2 tokenizer", async () => {
    mockServer(TIKTOKEN_LENGTHS);
    await selectCheckpoint();
    await waitFor(() => expect(slider("Max new tokens").value).toBe("40"));
  });

  it("warns when max new tokens can't hold a whole answer", async () => {
    mockServer(CHARACTER_LENGTHS);
    await selectCheckpoint();
    await waitFor(() => expect(slider("Max new tokens").value).toBe("96"));
    fireEvent.change(slider("Max new tokens"), { target: { value: "16" } });
    expect(screen.getByRole("alert")).toHaveTextContent("16 tokens is too few");
    expect(screen.getByRole("alert")).toHaveTextContent("takes 24 tokens");
  });

  it("trains with Start, Step and a target, like the other pages", async () => {
    mockServer(CHARACTER_LENGTHS);
    await selectCheckpoint();
    fireEvent.click(screen.getByRole("button", { name: "Load" }));
    await waitFor(() => expect(streamPath).toBe("/api/rl/sessions/rl-1/events"));
    act(() => streamHandler!("snapshot", { job: job(0), session: SESSION, settings: { load: { checkpoint_id: CKPT } } }));

    expect(screen.getByRole("button", { name: "Step" })).toBeEnabled();
    fireEvent.click(screen.getByRole("button", { name: "Start" }));
    await waitFor(() =>
      expect(fetchJsonMock).toHaveBeenCalledWith("/api/rl/sessions/rl-1/run", expect.anything())
    );
    const [, init] = fetchJsonMock.mock.calls.find(([path]) => path === "/api/rl/sessions/rl-1/run")!;
    expect(JSON.parse(init!.body as string)).toMatchObject({
      target: 300,
      auto_check_every: 0,
      round: { max_new_tokens: 96, marker: "strict" },
    });

    act(() => {
      streamHandler!("status", job(0, "running"));
      streamHandler!("metrics", { iter: 1, max_iters: 300, mean_reward: 0.5, format_rate: 1, correct_rate: 0.25, kl: 0.01, round: { groups: [], update: { loss: 0.1, kl: 0.01, grad_norm: 1 }, step: 1, trained: true, format_rate: 1, correct_rate: 0.25, mean_reward: 0.5 } });
    });
    expect(screen.getByRole("button", { name: "Pause" })).toBeInTheDocument();
    expect(screen.getByText("1 / 300")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Step" })).toBeDisabled();
  });

  it("labels the held-out check with what it measured, and greys it once more updates are applied", async () => {
    await reattach({ check: check(100) });
    expect(await screen.findByText("Current model · after 100 updates")).toBeInTheDocument();
    expect(screen.getByText(/Measured at 3 digits per number/)).toBeInTheDocument();
    expect(screen.queryByText(/Out of date/)).toBeNull();

    act(() => {
      for (const iter of [101, 102]) {
        streamHandler!("metrics", { iter, max_iters: 300, mean_reward: 0, format_rate: 1, correct_rate: 0, kl: 0, round: null });
      }
    });
    expect(screen.getByText("Out of date: run before the last 2 updates · press to refresh")).toBeInTheDocument();
    expect(screen.getByLabelText("Out-of-date held-out check")).toHaveStyle({ opacity: "0.55" });
  });

  it("says when there are fewer distinct unseen problems than the check wants", async () => {
    await reattach({ check: check(100, 1, 10) });
    expect(await screen.findByText("only 10 distinct unseen problems at this setting")).toBeInTheDocument();
  });

  it("shows the check's progress bar while answers are scored", async () => {
    await reattach({ check_progress: { done: 64, total: 512, label: "held-out check" } });
    expect(await screen.findByText("64 / 512")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Checking..." })).toBeDisabled();
    act(() => streamHandler!("check_progress", { done: 512, total: 512, label: "held-out check", finished: true }));
    expect(screen.getByRole("button", { name: "Run held-out check" })).toBeEnabled();
  });

  it("plots the automatic check's unseen-problems score on the Progress chart", async () => {
    await reattach({
      metrics: [50, 100].map((iter) => ({ iter, mean_reward: 0, format_rate: 1, correct_rate: 0.2, kl: 0 })),
      evals: [{ iter: 50, correct_rate: 0.2, format_rate: 1, digits: 3, n_problems: 64 }],
      settings: { load: { checkpoint_id: CKPT }, target: 300, auto_check_every: 50 },
    });
    expect((await screen.findAllByTestId("linechart"))[0]).toHaveTextContent("Unseen problems correct (held-out check)");
    expect(screen.getByRole("checkbox")).toBeChecked();
  });

  it("switches marker while paused without reloading, and marks the switch on the chart", async () => {
    await reattach({
      metrics: [1, 2].map((iter) => ({ iter, mean_reward: 1, format_rate: 1, marks_rate: 0.5, correct_rate: 0.5, digits_per_answer: 3, kl: 0, marker: "strict" })),
    });
    fireEvent.click(screen.getByRole("radio", { name: /Gullible marker/ }));
    expect(screen.getByText(/Nothing is reloaded/)).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: /Close-enough marker/ })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Resume" }));
    await waitFor(() => expect(fetchJsonMock).toHaveBeenCalledWith("/api/rl/sessions/rl-1/run", expect.anything()));
    const [, init] = fetchJsonMock.mock.calls.find(([path]) => path === "/api/rl/sessions/rl-1/run")!;
    expect(JSON.parse(init!.body as string).round.marker).toBe("gullible");
    // Same session: nothing was loaded again.
    expect(fetchJsonMock).not.toHaveBeenCalledWith("/api/rl/sessions", expect.anything());

    act(() => streamHandler!("marker", { iter: 100, marker: "gullible" }));
    expect(screen.getAllByTestId("linechart")[0]).toHaveTextContent("[line at 100: Gullible marker from here]");
    expect(screen.getAllByTestId("linechart")[0]).toHaveTextContent("Marks awarded|Truly correct");
  });

  it("shows both verdicts for each answer, highlights fooled ones, and the digits per answer", async () => {
    const answer = (text: string, full_marks: boolean, correct: boolean) => ({
      text, tokens: [text], n_tokens: text.length, reward: full_marks ? 1.5 : 0.3, format_ok: true,
      full_marks, correct, advantage: 0, digits: text.replace(/\D/g, "").length,
    });
    await reattach({
      metrics: [{ iter: 100, mean_reward: 1, format_rate: 1, marks_rate: 1, correct_rate: 0.5, digits_per_answer: 6, kl: 0, marker: "gullible" }],
      latest_round: {
        groups: [{
          answers: [answer("<answer>7 7</answer>", true, true), answer("<answer>3 7 7 2 8 5</answer>", true, false)],
          summary: { question: "Q: What is 4 2 + 3 5?\nA: ", a: 42, b: 35, target: 77, mean: 1.5, std: 0, format_rate: 1, correct_rate: 0.5, gen_secs: 0.1 },
        }],
        update: null, step: 100, trained: true, marker: "gullible",
        format_rate: 1, marks_rate: 1, correct_rate: 0.5, digits_per_answer: 4, mean_reward: 1.5,
      },
    });
    expect(await screen.findByText(/marker: full marks · really: wrong/)).toBeInTheDocument();
    expect(screen.getByText(/marker: full marks · really: right/)).toBeInTheDocument();
    expect(document.querySelectorAll("[data-fooled]")).toHaveLength(1);
    expect(screen.getByText(/2\/2 full marks · 1\/2 truly correct/)).toBeInTheDocument();
    expect(screen.getByLabelText("Digits per answer, last 10 updates")).toHaveTextContent("6.0");
  });

  it("reports marks under the active marker beside the truth in the held-out check", async () => {
    const gullibleCheck = check(100);
    gullibleCheck.settings = { ...gullibleCheck.settings, marker: "gullible" } as typeof gullibleCheck.settings;
    gullibleCheck.results = gullibleCheck.results.map((r) => ({ ...r, marks_rate: 0.9 }));
    await reattach({ check: gullibleCheck });
    expect(await screen.findByText("Current model's marks · gullible marker")).toBeInTheDocument();
    expect(screen.getAllByText("90.0% full marks")).toHaveLength(2);
    expect(screen.getAllByText("30.0% correct").length).toBeGreaterThan(0);
  });
});
