import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ChatPage } from "../pages/Chat";
import * as apiModule from "../services/api";
import * as streamModule from "../services/chatStream";

import type { MessageItem } from "../types";

function deferred<T>() {
  let resolve!: (val: T) => void;
  let reject!: (err?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function renderChat(theme: "light" | "dark" = "light") {
  const onToggleTheme = vi.fn();
  const onSignOut = vi.fn();
  const result = render(
    <MemoryRouter>
      <ChatPage theme={theme} onToggleTheme={onToggleTheme} onSignOut={onSignOut} />
    </MemoryRouter>
  );
  return { onToggleTheme, onSignOut, container: result.container };
}

describe("ChatPage redesign & Bug A/B fixes", () => {
  beforeEach(() => {
    Element.prototype.scrollIntoView = vi.fn();
    vi.spyOn(apiModule.api, "listDocuments").mockResolvedValue({ documents: [] });
    vi.spyOn(apiModule.api, "listChats").mockResolvedValue({ chats: [] });
    vi.spyOn(apiModule.api, "getUsage").mockResolvedValue({ questionsToday: 1, dailyCap: 50 });
    vi.spyOn(apiModule.api, "getHealth").mockResolvedValue({
      status: "ok",
      groqConfigured: true,
      geminiConfigured: true,
      serperConfigured: true,
    });
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it("Bug A: skips listMessages for a chat just created by sendQuestion and preserves optimistic + streamed messages", async () => {
    vi.spyOn(apiModule.api, "createChat").mockResolvedValue({ chatId: "chat-new-1" });
    const listMessagesSpy = vi
      .spyOn(apiModule.api, "listMessages")
      .mockResolvedValue({ messages: [] });

    vi.spyOn(streamModule, "streamChatMessage").mockImplementation(async (_id, _q, callbacks) => {
      callbacks.onFrame({ type: "token", text: "Hello there!" });
      callbacks.onFrame({
        type: "done",
        messageId: "m-1",
        text: "Hello there!",
        citations: [],
        agentRoute: "DIRECT",
        latencyMs: 180,
      });
    });

    renderChat();

    const textarea = await screen.findByPlaceholderText(/Ask anything/i);
    fireEvent.change(textarea, { target: { value: "hello" } });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    expect(await screen.findByText("hello")).toBeInTheDocument();
    expect(await screen.findByText("Hello there!")).toBeInTheDocument();

    expect(listMessagesSpy).not.toHaveBeenCalledWith("chat-new-1");
    expect(screen.getByText("hello")).toBeInTheDocument();
    expect(screen.getByText("Hello there!")).toBeInTheDocument();
  });

  it("Bug A: ignores stale listMessages responses after switching to another chat", async () => {
    const slowChat1 = deferred<{ messages: MessageItem[] }>();
    const fastChat2 = deferred<{ messages: MessageItem[] }>();

    vi.spyOn(apiModule.api, "listChats").mockResolvedValue({
      chats: [
        {
          chatId: "chat-1",
          documentId: "WEB",
          documentIds: [],
          title: "First chat",
          summary: "",
          messageCount: 1,
          createdAt: "2026-01-01T00:00:00Z",
          updatedAt: "2026-01-01T00:00:00Z",
        },
        {
          chatId: "chat-2",
          documentId: "WEB",
          documentIds: [],
          title: "Second chat",
          summary: "",
          messageCount: 1,
          createdAt: "2026-01-01T00:00:00Z",
          updatedAt: "2026-01-01T00:00:00Z",
        },
      ],
    });

    vi.spyOn(apiModule.api, "listMessages").mockImplementation((chatId) => {
      if (chatId === "chat-1") return slowChat1.promise;
      return fastChat2.promise;
    });

    renderChat();

    const firstBtn = await screen.findByRole("button", { name: "First chat" });
    const secondBtn = screen.getByRole("button", { name: "Second chat" });

    fireEvent.click(firstBtn);
    fireEvent.click(secondBtn);

    await act(async () => {
      fastChat2.resolve({
        messages: [
          {
            messageId: "m2",
            role: "assistant",
            text: "Reply from chat two",
            citations: [],
            createdAt: "2026-01-01T00:00:00Z",
          },
        ],
      });
    });

    expect(await screen.findByText("Reply from chat two")).toBeInTheDocument();

    await act(async () => {
      slowChat1.resolve({
        messages: [
          {
            messageId: "m1",
            role: "assistant",
            text: "Stale reply from chat one",
            citations: [],
            createdAt: "2026-01-01T00:00:00Z",
          },
        ],
      });
    });

    expect(screen.getByText("Reply from chat two")).toBeInTheDocument();
    expect(screen.queryByText("Stale reply from chat one")).not.toBeInTheDocument();
  });

  it("Bug B: shows user message, typing indicator, Stop button immediately before createChat/first token, ignores Enter while streaming, and shows 10s slow notice", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const createChatDef = deferred<{ chatId: string }>();
    const streamDef = deferred<void>();
    let capturedCallbacks: streamModule.StreamCallbacks | null = null;

    const createChatSpy = vi
      .spyOn(apiModule.api, "createChat")
      .mockReturnValue(createChatDef.promise);

    vi.spyOn(streamModule, "streamChatMessage").mockImplementation(async (_id, _q, callbacks) => {
      capturedCallbacks = callbacks;
      await streamDef.promise;
    });

    const { container } = renderChat();

    const textarea = screen.getByPlaceholderText(/Ask anything/i) as HTMLTextAreaElement;
    fireEvent.change(textarea, { target: { value: "hello" } });
    fireEvent.keyDown(textarea, { key: "Enter", shiftKey: false });

    // Immediate visual feedback BEFORE createChat even resolves
    expect(screen.getByText("hello")).toBeInTheDocument();
    expect(screen.getByText("Thinking…")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Stop generating" })).toBeInTheDocument();

    // Pressing Enter while streaming must be ignored
    fireEvent.change(textarea, { target: { value: "second question" } });
    fireEvent.keyDown(textarea, { key: "Enter", shiftKey: false });
    expect(createChatSpy).toHaveBeenCalledTimes(1);
    expect(textarea.value).toBe("second question");
    expect(container.querySelector(".messages-list")).not.toHaveTextContent("second question");

    // Advance 10s with no SSE frames yet
    await act(async () => {
      await vi.advanceTimersByTimeAsync(10_100);
    });
    expect(
      screen.getByText("Still working — the first answer can take a few seconds")
    ).toBeInTheDocument();

    // Resolve createChat + deliver first token
    await act(async () => {
      createChatDef.resolve({ chatId: "chat-fast-1" });
    });

    await waitFor(() => expect(capturedCallbacks).not.toBeNull());

    await act(async () => {
      capturedCallbacks!.onFrame({ type: "token", text: "Hi!" });
      capturedCallbacks!.onFrame({
        type: "done",
        messageId: "m-done",
        text: "Hi!",
        citations: [],
        agentRoute: "DIRECT",
        latencyMs: 300,
      });
      streamDef.resolve();
    });

    expect(screen.getByText("Hi!")).toBeInTheDocument();
    expect(
      screen.queryByText("Still working — the first answer can take a few seconds")
    ).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Send message" })).toBeInTheDocument();
  });

  it("renders file-based suggestion cards when READY documents exist and calls theme toggle", async () => {
    vi.spyOn(apiModule.api, "listDocuments").mockResolvedValue({
      documents: [
        {
          documentId: "doc-1",
          filename: "paper.pdf",
          fileType: "pdf",
          status: "READY",
          pages: 10,
          chunkCount: 25,
          sizeBytes: 12000,
          createdAt: "2026-01-01T00:00:00Z",
        },
      ],
    });

    const { onToggleTheme } = renderChat();

    expect(await screen.findByText("Explain a topic simply")).toBeInTheDocument();
    expect(screen.getByText("Latest news on…")).toBeInTheDocument();
    expect(await screen.findByText("Summarise this file")).toBeInTheDocument();
    expect(screen.getByText("Key points from…")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Toggle dark mode" }));
    expect(onToggleTheme).toHaveBeenCalledTimes(1);
  });
});
