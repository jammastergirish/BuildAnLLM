"use client";

import { useEffect, useRef, useState } from "react";
import { API_BASE_URL } from "./env";

export type StreamStatus = "idle" | "connecting" | "connected" | "reconnecting" | "closed";

const EVENT_TYPES = [
  "snapshot",
  "status",
  "metrics",
  "eval",
  "checkpoint",
  "log",
  "sample",
  "check_progress",
  "marker",
  "done",
  "error",
] as const;

const MAX_BACKOFF_MS = 10_000;

/**
 * Follow a training job's event stream.
 *
 * The server opens every stream with a "snapshot" event holding the job's
 * whole history, so reconnecting after a drop rebuilds the page rather than
 * leaving a gap. If the connection drops while the job is still going, this
 * reconnects after 1 s, 2 s, 4 s, ... up to 10 s, and reports "reconnecting"
 * so the page can say so. Once the job has finished ("done" or "error"), it
 * stops.
 *
 * Each event goes straight to `onEvent` as it arrives, rather than through
 * one state update per event, so a fast run doesn't force a re-render for
 * every message.
 */
export function useJobStream(
  path: string | undefined,
  onEvent: (type: string, payload: any) => void
): { status: StreamStatus } {
  const handlerRef = useRef(onEvent);
  handlerRef.current = onEvent;
  const [status, setStatus] = useState<StreamStatus>("idle");

  useEffect(() => {
    if (!path) {
      setStatus("idle");
      return;
    }
    let source: EventSource | null = null;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let attempt = 0;
    let finished = false;
    let disposed = false;

    const connect = () => {
      if (disposed) return;
      setStatus(attempt === 0 ? "connecting" : "reconnecting");
      const current = new EventSource(`${API_BASE_URL}${path}`);
      source = current;

      EVENT_TYPES.forEach((type) => {
        current.addEventListener(type, (event) => {
          const data = (event as MessageEvent).data;
          // The browser's own "error" event (a dropped connection) has no data;
          // onerror below deals with it.
          if (type === "error" && data === undefined) return;
          attempt = 0;
          setStatus("connected");
          let payload: unknown = null;
          try {
            payload = data ? JSON.parse(data) : null;
          } catch {
            return;
          }
          handlerRef.current(type, payload);
          if (type === "done" || type === "error") {
            finished = true;
            current.close();
            setStatus("closed");
          }
        });
      });

      current.onerror = () => {
        current.close();
        if (finished || disposed) return;
        attempt += 1;
        setStatus("reconnecting");
        timer = setTimeout(connect, Math.min(MAX_BACKOFF_MS, 1000 * 2 ** (attempt - 1)));
      };
    };

    connect();
    return () => {
      disposed = true;
      if (timer) clearTimeout(timer);
      source?.close();
    };
  }, [path]);

  return { status };
}
