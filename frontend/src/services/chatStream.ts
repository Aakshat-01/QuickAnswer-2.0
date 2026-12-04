import { getIdToken } from "./auth";
import type { Citation } from "../types";

export type StreamFrame =
  | { type: "token"; text: string }
  | { type: "replace"; text: string }
  | {
      type: "done";
      messageId: string;
      text?: string;
      citations: Citation[];
      agentUsed?: string;
      agentRoute?: string;
      latencyMs?: number;
    }
  | { type: "error"; message: string };

export interface StreamCallbacks {
  onFrame: (frame: StreamFrame) => void;
  onUnexpectedDrop?: () => void;
}

const API_BASE = (import.meta.env.VITE_API_URL || import.meta.env.VITE_API_BASE_URL || "").replace(
  /\/+$/,
  ""
);

export async function streamChatMessage(
  chatId: string,
  question: string,
  callbacks: StreamCallbacks,
  options?: {
    signal?: AbortSignal;
    getToken?: () => Promise<string | null>;
    refreshTokenFn?: () => Promise<string | null>;
  }
): Promise<void> {
  const getToken = options?.getToken ?? getIdToken;
  let token = await getToken();

  const doFetch = (authToken: string | null) =>
    fetch(`${API_BASE}/api/chats/${encodeURIComponent(chatId)}/messages`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
        ...(authToken ? { Authorization: `Bearer ${authToken}` } : {}),
      },
      body: JSON.stringify({ question }),
      signal: options?.signal,
    });

  let res: Response;
  try {
    res = await doFetch(token);
    if (res.status === 401 && options?.refreshTokenFn) {
      const nextToken = await options.refreshTokenFn();
      if (nextToken) {
        token = nextToken;
        res = await doFetch(token);
      }
    }
  } catch {
    callbacks.onUnexpectedDrop?.();
    return;
  }

  if (!res.ok || !res.body) {
    let message = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.error) message = data.error;
    } catch {
      // Keep status fallback
    }
    callbacks.onFrame({ type: "error", message });
    return;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let receivedTerminal = false;

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop() ?? "";

      for (const block of blocks) {
        const dataLines = block
          .split(/\r?\n/)
          .filter((line) => line.startsWith("data:"))
          .map((line) => line.slice(5).trimStart());

        if (dataLines.length === 0) continue;
        const payload = dataLines.join("\n");
        try {
          const frame = JSON.parse(payload) as StreamFrame;
          if (frame.type === "done" || frame.type === "error") {
            receivedTerminal = true;
          }
          callbacks.onFrame(frame);
        } catch {
          // Ignore malformed SSE event
        }
      }
    }

    if (!receivedTerminal) {
      callbacks.onUnexpectedDrop?.();
    }
  } catch {
    if (!receivedTerminal) {
      callbacks.onUnexpectedDrop?.();
    }
  }
}
