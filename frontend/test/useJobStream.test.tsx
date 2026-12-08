import { act, render, screen } from "@testing-library/react";

import { useJobStream } from "../lib/useJobStream";

class FakeEventSource {
  static instances: FakeEventSource[] = [];
  url: string;
  listeners = new Map<string, Array<(event: MessageEvent) => void>>();
  onerror: ((event?: Event) => void) | null = null;
  closed = false;

  constructor(url: string) {
    this.url = url;
    FakeEventSource.instances.push(this);
  }

  addEventListener(type: string, callback: (event: MessageEvent) => void) {
    const bucket = this.listeners.get(type) ?? [];
    bucket.push(callback);
    this.listeners.set(type, bucket);
  }

  emit(type: string, payload: unknown) {
    const data = typeof payload === "string" ? payload : JSON.stringify(payload);
    (this.listeners.get(type) ?? []).forEach((callback) => callback({ data } as MessageEvent));
  }

  drop() {
    this.onerror?.();
  }

  close() {
    this.closed = true;
  }
}

function StreamTest({ path, seen }: { path?: string; seen: string[] }) {
  const { status } = useJobStream(path, (type) => {
    seen.push(type);
  });
  return <div data-testid="status">{status}</div>;
}

describe("useJobStream", () => {
  beforeEach(() => {
    FakeEventSource.instances = [];
    vi.stubGlobal("EventSource", FakeEventSource);
  });

  it("hands every event to the handler, in order, even in one burst", () => {
    const seen: string[] = [];
    render(<StreamTest path="/events" seen={seen} />);
    act(() => {
      const source = FakeEventSource.instances[0];
      source.emit("snapshot", { job: {} });
      source.emit("status", { status: "paused" });
      source.emit("metrics", { iter: 5 });
    });
    expect(seen).toEqual(["snapshot", "status", "metrics"]);
    expect(screen.getByTestId("status")).toHaveTextContent("connected");
  });

  it("reconnects with a backoff after the stream drops, and says so", () => {
    vi.useFakeTimers();
    try {
      const seen: string[] = [];
      render(<StreamTest path="/events" seen={seen} />);
      act(() => {
        FakeEventSource.instances[0].drop();
      });
      expect(FakeEventSource.instances[0].closed).toBe(true);
      expect(screen.getByTestId("status")).toHaveTextContent("reconnecting");

      act(() => {
        vi.advanceTimersByTime(1000);
      });
      expect(FakeEventSource.instances).toHaveLength(2);

      // A second drop waits longer (2 s) before trying again.
      act(() => {
        FakeEventSource.instances[1].drop();
        vi.advanceTimersByTime(1000);
      });
      expect(FakeEventSource.instances).toHaveLength(2);
      act(() => {
        vi.advanceTimersByTime(1000);
      });
      expect(FakeEventSource.instances).toHaveLength(3);

      // The new connection's snapshot puts the page right again.
      act(() => {
        FakeEventSource.instances[2].emit("snapshot", { job: {} });
      });
      expect(screen.getByTestId("status")).toHaveTextContent("connected");
    } finally {
      vi.useRealTimers();
    }
  });

  it("stops for good once the job has finished", () => {
    vi.useFakeTimers();
    try {
      render(<StreamTest path="/events" seen={[]} />);
      act(() => {
        FakeEventSource.instances[0].emit("done", { status: "completed" });
      });
      expect(screen.getByTestId("status")).toHaveTextContent("closed");
      act(() => {
        FakeEventSource.instances[0].drop();
        vi.advanceTimersByTime(30_000);
      });
      expect(FakeEventSource.instances).toHaveLength(1);
    } finally {
      vi.useRealTimers();
    }
  });

  it("ignores the browser's own error event, which has no data", () => {
    const seen: string[] = [];
    render(<StreamTest path="/events" seen={seen} />);
    act(() => {
      (FakeEventSource.instances[0].listeners.get("error") ?? []).forEach((cb) => cb({} as MessageEvent));
    });
    expect(seen).toEqual([]);
  });

  it("doesn't connect without a job", () => {
    render(<StreamTest seen={[]} />);
    expect(FakeEventSource.instances).toHaveLength(0);
  });
});
