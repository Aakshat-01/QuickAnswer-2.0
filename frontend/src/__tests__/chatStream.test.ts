import { afterEach, describe, expect, it, vi } from "vitest";
import { streamChatMessage, type StreamFrame } from "../services/chatStream";

function makeSseStream(chunks: string[]) {
  const encoder = new TextEncoder();
  let idx = 0;
  return new ReadableStream<Uint8Array>({
    pull(controller) {
      if (idx < chunks.length) {
        controller.enqueue(encoder.encode(chunks[idx++]));
      } else {
        controller.close();
      }
    },
  });
}

describe("streamChatMessage (SSE)", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("streams token and done SSE frames", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        makeSseStream([
          'event: token\ndata: {"type":"token","text":"Hello "}\n\n',
          'event: done\ndata: {"type":"done","messageId":"m1","text":"Hello world [1]","citations":[{"index":1,"filename":"doc.pdf","page":2,"excerpt":"hello"}],"agentRoute":"DOC_QA","latencyMs":120}\n\n',
        ]),
        { status: 200, headers: { "Content-Type": "text/event-stream" } }
      )
    );

    const frames: StreamFrame[] = [];
    const onDrop = vi.fn();

    await streamChatMessage(
      "chat-1",
      "Hi",
      { onFrame: (f) => frames.push(f), onUnexpectedDrop: onDrop },
      { getToken: async () => "access-jwt" }
    );

    expect(fetchSpy).toHaveBeenCalledWith(
      "/api/chats/chat-1/messages",
      expect.objectContaining({
        method: "POST",
        headers: expect.objectContaining({ Authorization: "Bearer access-jwt" }),
      })
    );
    expect(frames).toHaveLength(2);
    expect(frames[0]).toEqual({ type: "token", text: "Hello " });
    expect(frames[1].type).toBe("done");
    expect(onDrop).not.toHaveBeenCalled();
  });

  it("fires onUnexpectedDrop when stream ends without a terminal done/error event", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        makeSseStream(['event: token\ndata: {"type":"token","text":"Partial..."}\n\n']),
        { status: 200, headers: { "Content-Type": "text/event-stream" } }
      )
    );

    const onDrop = vi.fn();
    await streamChatMessage(
      "chat-1",
      "Hi",
      { onFrame: vi.fn(), onUnexpectedDrop: onDrop },
      { getToken: async () => "access-jwt" }
    );

    expect(onDrop).toHaveBeenCalledTimes(1);
  });
});
