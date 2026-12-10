import type { Mock } from "vitest";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";

import FinetunePage from "../../app/finetune/page";
import type { ArithmeticLengths } from "../../lib/arithmetic";
import { fetchJson } from "../../lib/api";
import { useDemoMode } from "../../lib/demo";
import { CHARACTER_LENGTHS, TIKTOKEN_LENGTHS } from "../fixtures/arithmetic";

// Keep the page's event handler, so a test can play a job's events into it.
let streamHandler: ((type: string, payload: any) => void) | null = null;
vi.mock("../../lib/useJobStream", () => ({
  useJobStream: (_path: string | undefined, onEvent: (type: string, payload: any) => void) => {
    streamHandler = onEvent;
    return { status: "idle" };
  },
}));
vi.mock("../../lib/useScrollSpy", () => ({
  useScrollSpy: () => ({ activeSection: "", setActiveSection: vi.fn() }),
}));
vi.mock("../../components/Heatmap", () => ({ default: () => <div /> }));
vi.mock("../../components/LineChart", () => ({ default: () => <div /> }));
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
const HELD_OUT_PROMPT = "Q: What is 5 5 7 + 6 5 2?\nA: ";

function mockServer(lengths: ArithmeticLengths, currentJob: unknown = null) {
  fetchJsonMock.mockImplementation(async (path) => {
    if (path === "/api/checkpoints") {
      return { checkpoints: [{ id: "ckpt-1", name: "final_model.pt", mtime: 100, is_finetuned: false }] };
    }
    if (path === "/api/checkpoints/ckpt-1") return { cfg: { n_layers: 2, n_heads: 2 }, arithmetic: lengths };
    if (String(path).startsWith("/api/finetune/sample-prompt")) {
      return { prompt: String(path).endsWith("arithmetic") ? HELD_OUT_PROMPT : "What is Python?" };
    }
    if (path === "/api/jobs/current") return { job: currentJob };
    if (path === "/api/finetune/jobs") return { job_id: "job-1", status: "running", iter: 0, max_iters: 3000 };
    return {};
  });
}

// The labelled number inputs in the Hyperparameters and Samples sections.
const inputUnder = (label: string) =>
  screen.getByText(label, { selector: "label" }).parentElement!.querySelector("input") as HTMLInputElement;

async function chooseArithmetic() {
  render(<FinetunePage />);
  await waitFor(() => expect(fetchJsonMock).toHaveBeenCalledWith("/api/checkpoints/ckpt-1"));
  fireEvent.click(screen.getByRole("button", { name: "Arithmetic (for RL)" }));
}

describe("FinetunePage with the arithmetic dataset", () => {
  beforeEach(() => {
    fetchJsonMock.mockReset();
    vi.mocked(useDemoMode).mockReturnValue(false);
    streamHandler = null;
  });

  it("fits Max Length to a character tokenizer: 53 tokens for the longest problem, plus 4", async () => {
    mockServer(CHARACTER_LENGTHS);
    await chooseArithmetic();
    await waitFor(() => expect(inputUnder("Max Length").value).toBe("57"));
    // A sample needs room for one whole answer: 24 characters, plus 4.
    expect(inputUnder("Max new tokens").value).toBe("28");
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("fits Max Length to the GPT-2 tokenizer: 26 tokens, plus 4", async () => {
    mockServer(TIKTOKEN_LENGTHS);
    await chooseArithmetic();
    await waitFor(() => expect(inputUnder("Max Length").value).toBe("30"));
    expect(inputUnder("Max new tokens").value).toBe("14");
  });

  it("warns when Max Length can't hold a whole answer, and sends the samples' settings", async () => {
    mockServer(CHARACTER_LENGTHS);
    await chooseArithmetic();
    await waitFor(() => expect(inputUnder("Max Length").value).toBe("57"));
    fireEvent.change(inputUnder("Max Length"), { target: { value: "32" } });
    expect(screen.getAllByRole("alert")[0]).toHaveTextContent("Max Length 32 is too short");
    expect(screen.getAllByRole("alert")[0]).toHaveTextContent("take 53 tokens");

    // The empty prompt shows the held-out question it stands for.
    expect(inputUnder("Prompt").placeholder).toBe(HELD_OUT_PROMPT);
    fireEvent.click(screen.getByRole("button", { name: "Start Supervised Fine-Tuning" }));
    await waitFor(() => expect(fetchJsonMock).toHaveBeenCalledWith("/api/finetune/jobs", expect.anything()));
    const [, init] = fetchJsonMock.mock.calls.find(([path]) => path === "/api/finetune/jobs")!;
    const payload = JSON.parse((init!.body as FormData).get("payload") as string);
    expect(payload.max_length).toBe(32);
    expect(payload.sampling).toEqual({ prompt: "", interval: 250, max_new_tokens: 28 });
  });

  it("shows each sample's score and whether it is right, and restores them on reattach", async () => {
    mockServer(CHARACTER_LENGTHS, {
      job_id: "job-1", kind: "finetune", status: "running", iter: 500, max_iters: 3000, created_at: 0, active: true,
    });
    render(<FinetunePage />);
    await waitFor(() => expect(fetchJsonMock).toHaveBeenCalledWith("/api/jobs/current"));
    const sample = (iter: number, text: string, correct: number, answer: object, likeliest?: object) => ({
      iter, elapsed_time: iter, on_demand: false, prompt: HELD_OUT_PROMPT, text,
      scores: [
        { digits: 2, format: 32, correct: correct + 10, total: 32 },
        { digits: 3, format: 32, correct, total: 32 },
      ],
      answer, likeliest,
    });
    act(() => {
      streamHandler!("snapshot", {
        job: { job_id: "job-1", kind: "finetune", status: "running", iter: 500, max_iters: 3000 },
        settings: { checkpoint_id: "ckpt-1", dataset: "arithmetic", sampling: { prompt: HELD_OUT_PROMPT, interval: 250, max_new_tokens: 28 } },
        samples: [
          sample(250, "<answer>1 1 0 0</answer>", 1, { target: 1209, format_ok: true, correct: false }),
          // The sample, drawn at temperature 0.8, got it right; the likeliest
          // answer, which the score counts, did not.
          sample(500, "<answer>1 2 0 9</answer>", 9, { target: 1209, format_ok: true, correct: true },
            { text: "<answer>1 2 0 8</answer>", format_ok: true, correct: false }),
        ],
      });
    });
    // Both sizes of sum, each labelled.
    expect(await screen.findAllByText("2-digit sums: format 32/32 · correct 19/32")).not.toHaveLength(0);
    expect(screen.getAllByText("3-digit sums: format 32/32 · correct 9/32")).not.toHaveLength(0);
    expect(screen.getAllByText("✗ Wrong: the answer is 1 2 0 9").length).toBeGreaterThan(0);
    const likeliest = screen.getByText((_, el) => el?.tagName === "DIV" && /^Likeliest answer:/.test(el.textContent ?? ""));
    expect(likeliest).toHaveTextContent("Likeliest answer: <answer>1 2 0 8</answer> · ✗ Wrong: the answer is 1 2 0 9");
    expect(screen.getByText("Sampled at temperature 0.8, below: ✓ Right")).toBeInTheDocument();
    expect(screen.getByText("2 of 2")).toBeInTheDocument();
    // The run's own settings are shown, not refitted.
    expect(inputUnder("Max new tokens").value).toBe("28");
  });
});
