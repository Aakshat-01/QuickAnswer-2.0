import { useCallback, useEffect, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import type { ThemeMode } from "../App";
import { ChatHistory } from "../components/ChatHistory";
import { MessageBubble } from "../components/MessageBubble";
import { UploadButton } from "../components/UploadButton";
import { api } from "../services/api";
import { refreshAccessToken } from "../services/auth";
import { streamChatMessage, type StreamFrame } from "../services/chatStream";
import type { ChatItem, DocumentItem, HealthInfo, MessageItem, UsageInfo } from "../types";

interface Props {
  theme: ThemeMode;
  onToggleTheme: () => void;
  onSignOut: () => void;
}

export function mergeChatMessages(
  local: MessageItem[],
  server: MessageItem[],
  sameChat: boolean
): MessageItem[] {
  if (!sameChat) return server;
  const unpersisted = local.filter((m) => {
    const isTemp = m.messageId.startsWith("u-") || m.messageId.startsWith("a-");
    if (!isTemp) return false;
    return !server.some(
      (s) => s.messageId === m.messageId || (s.role === m.role && s.text === m.text)
    );
  });
  return [...server, ...unpersisted];
}

export function ChatPage({ theme, onToggleTheme, onSignOut }: Props) {
  const [searchParams, setSearchParams] = useSearchParams();
  const initialDoc = searchParams.get("doc");

  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>(
    initialDoc && initialDoc !== "WEB" ? [initialDoc] : []
  );
  const [chats, setChats] = useState<ChatItem[]>([]);
  const [activeChatId, setActiveChatId] = useState<string | null>(null);
  const [messages, setMessages] = useState<MessageItem[]>([]);
  const [usage, setUsage] = useState<UsageInfo | null>(null);
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [question, setQuestion] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [slowWaiting, setSlowWaiting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [attachOpen, setAttachOpen] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const userAbortedRef = useRef(false);
  const pendingQuestionRef = useRef<string>("");
  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const slowTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const activeChatIdRef = useRef<string | null>(activeChatId);
  activeChatIdRef.current = activeChatId;
  const messagesChatIdRef = useRef<string | null>(null);
  const streamingChatIdRef = useRef<string | null>(null);
  const skipNextLoadChatIdRef = useRef<string | null>(null);
  const loadSeqRef = useRef(0);

  const loadUsage = useCallback(async () => {
    try {
      setUsage(await api.getUsage());
    } catch {
      // Non-blocking
    }
  }, []);

  const loadDocuments = useCallback(async () => {
    try {
      const res = await api.listDocuments();
      setDocuments(res.documents);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load files.");
    }
  }, []);

  const loadChats = useCallback(async () => {
    try {
      const res = await api.listChats();
      setChats(res.chats);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load chat history.");
    }
  }, []);

  const loadMessages = useCallback(async (chatId: string) => {
    const seq = ++loadSeqRef.current;
    try {
      const res = await api.listMessages(chatId);
      if (seq !== loadSeqRef.current) return;
      if (activeChatIdRef.current !== chatId) return;
      if (streamingChatIdRef.current === chatId) return;

      const sameChat = messagesChatIdRef.current === chatId;
      messagesChatIdRef.current = chatId;
      setMessages((prev) => mergeChatMessages(prev, res.messages, sameChat));
    } catch (err) {
      if (seq !== loadSeqRef.current || activeChatIdRef.current !== chatId) return;
      setError(err instanceof Error ? err.message : "Failed to load messages.");
    }
  }, []);

  useEffect(() => {
    void loadDocuments();
    void loadChats();
    void loadUsage();
    void api.getHealth().then(setHealth).catch(() => {});
  }, [loadDocuments, loadChats, loadUsage]);

  useEffect(() => {
    activeChatIdRef.current = activeChatId;
    if (!activeChatId) {
      messagesChatIdRef.current = null;
      return;
    }
    if (skipNextLoadChatIdRef.current === activeChatId) {
      skipNextLoadChatIdRef.current = null;
      return;
    }
    void loadMessages(activeChatId);
  }, [activeChatId, loadMessages]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    if (el.scrollHeight > 0) {
      el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
    } else {
      el.style.height = "";
    }
  }, [question]);

  useEffect(() => {
    return () => {
      if (slowTimerRef.current) clearTimeout(slowTimerRef.current);
      abortRef.current?.abort();
    };
  }, []);

  function clearSlowTimer() {
    if (slowTimerRef.current) {
      clearTimeout(slowTimerRef.current);
      slowTimerRef.current = null;
    }
    setSlowWaiting(false);
  }

  function syncUrlDocs(docIds: string[]) {
    if (docIds.length > 0) {
      setSearchParams({ doc: docIds[0] });
    } else {
      setSearchParams({});
    }
  }

  async function applyDocIds(nextIds: string[]) {
    setSelectedDocIds(nextIds);
    syncUrlDocs(nextIds);
    const currentChatId = activeChatIdRef.current;
    if (currentChatId) {
      try {
        await api.updateChatFiles(currentChatId, nextIds);
        void loadChats();
      } catch {
        // Ignore if chat was deleted
      }
    }
  }

  async function handleToggleDoc(docId: string) {
    const exists = selectedDocIds.includes(docId);
    const next = exists
      ? selectedDocIds.filter((id) => id !== docId)
      : [...selectedDocIds, docId];
    await applyDocIds(next);
  }

  async function handleNewChat(docIdsOverride?: string[]): Promise<string | null> {
    if (streaming) {
      userAbortedRef.current = true;
      abortRef.current?.abort();
    }
    try {
      setError(null);
      const target = docIdsOverride ?? selectedDocIds;
      const { chatId } = await api.createChat(target);
      skipNextLoadChatIdRef.current = chatId;
      messagesChatIdRef.current = chatId;
      activeChatIdRef.current = chatId;
      setActiveChatId(chatId);
      setMessages([]);
      void loadChats();
      return chatId;
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to create conversation.");
      return null;
    }
  }

  function handleSelectChat(chat: ChatItem) {
    if (streaming) {
      userAbortedRef.current = true;
      abortRef.current?.abort();
    }
    if (chat.chatId !== activeChatIdRef.current) {
      messagesChatIdRef.current = null;
      setMessages([]);
    }
    activeChatIdRef.current = chat.chatId;
    setActiveChatId(chat.chatId);
    const ids =
      chat.documentIds && chat.documentIds.length > 0
        ? chat.documentIds
        : chat.documentId && chat.documentId !== "WEB"
        ? [chat.documentId]
        : [];
    setSelectedDocIds(ids);
    syncUrlDocs(ids);
  }

  async function handleDeleteChat(chatId: string) {
    try {
      await api.deleteChat(chatId);
      if (activeChatIdRef.current === chatId) {
        activeChatIdRef.current = null;
        messagesChatIdRef.current = null;
        setActiveChatId(null);
        setMessages([]);
      }
      await loadChats();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to delete conversation.");
    }
  }

  async function handleFileUploadedInChat(doc?: DocumentItem) {
    await loadDocuments();
    if (doc && doc.status === "READY" && !selectedDocIds.includes(doc.documentId)) {
      await applyDocIds([...selectedDocIds, doc.documentId]);
    }
  }

  function handleStopStreaming() {
    userAbortedRef.current = true;
    clearSlowTimer();
    abortRef.current?.abort();
  }

  async function sendQuestion(textToSend: string, docIdsOverride?: string[]) {
    const trimmed = textToSend.trim();
    if (!trimmed || streaming) return;

    setError(null);
    setAttachOpen(false);
    pendingQuestionRef.current = trimmed;
    setQuestion("");
    setStreaming(true);
    setSlowWaiting(false);
    userAbortedRef.current = false;

    const now = new Date().toISOString();
    const suffix = `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
    const optimisticUserId = `u-${suffix}`;
    const optimisticAssistantId = `a-${suffix}`;

    setMessages((prev) => [
      ...prev,
      {
        messageId: optimisticUserId,
        role: "user",
        text: trimmed,
        citations: [],
        createdAt: now,
      },
      {
        messageId: optimisticAssistantId,
        role: "assistant",
        text: "",
        citations: [],
        createdAt: now,
      },
    ]);

    if (slowTimerRef.current) clearTimeout(slowTimerRef.current);
    slowTimerRef.current = setTimeout(() => {
      setSlowWaiting(true);
    }, 10_000);

    let chatId = activeChatIdRef.current;
    if (!chatId) {
      try {
        const target = docIdsOverride ?? selectedDocIds;
        const created = await api.createChat(target);
        chatId = created.chatId;
        skipNextLoadChatIdRef.current = chatId;
        messagesChatIdRef.current = chatId;
        activeChatIdRef.current = chatId;
        setActiveChatId(chatId);
        void loadChats();
      } catch (err) {
        clearSlowTimer();
        setStreaming(false);
        setError(err instanceof Error ? err.message : "Unable to create conversation.");
        setMessages((prev) =>
          prev.map((m) =>
            m.messageId === optimisticAssistantId
              ? { ...m, retryable: true, originalQuestion: trimmed }
              : m
          )
        );
        return;
      }
    }

    streamingChatIdRef.current = chatId;
    messagesChatIdRef.current = chatId;

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    const updateAssistant = (updater: (m: MessageItem) => MessageItem) => {
      setMessages((prev) =>
        prev.map((m) => (m.messageId === optimisticAssistantId ? updater(m) : m))
      );
    };

    try {
      await streamChatMessage(
        chatId,
        trimmed,
        {
          onUnexpectedDrop: () => {
            clearSlowTimer();
            if (userAbortedRef.current) return;
            updateAssistant((m) => ({
              ...m,
              retryable: true,
              originalQuestion: pendingQuestionRef.current,
            }));
          },
          onFrame: (frame: StreamFrame) => {
            clearSlowTimer();
            if (frame.type === "token") {
              updateAssistant((m) => ({ ...m, text: m.text + frame.text }));
            } else if (frame.type === "replace") {
              updateAssistant((m) => ({ ...m, text: frame.text }));
            } else if (frame.type === "done") {
              updateAssistant((m) => ({
                ...m,
                messageId: frame.messageId,
                text: frame.text ?? m.text,
                citations: frame.citations,
                agentUsed: frame.agentRoute ?? frame.agentUsed,
                agentRoute: frame.agentRoute ?? frame.agentUsed,
                latencyMs: frame.latencyMs,
                retryable: false,
              }));
              void loadUsage();
              void loadChats();
            } else if (frame.type === "error") {
              setError(frame.message);
              updateAssistant((m) =>
                !m.text
                  ? { ...m, retryable: true, originalQuestion: pendingQuestionRef.current }
                  : m
              );
            }
          },
        },
        { signal: controller.signal, refreshTokenFn: refreshAccessToken }
      );
    } finally {
      clearSlowTimer();
      streamingChatIdRef.current = null;
      setStreaming(false);
      abortRef.current = null;
    }
  }

  function fillComposerPrompt(prefix: string, ensureDoc: boolean) {
    if (ensureDoc && selectedDocIds.length === 0 && readyDocs.length > 0) {
      void applyDocIds([readyDocs[0].documentId]);
    }
    setQuestion(prefix);
    requestAnimationFrame(() => {
      const el = textareaRef.current;
      if (el) {
        el.focus();
        el.setSelectionRange(prefix.length, prefix.length);
      }
    });
  }

  async function handleSuggestionSummarise() {
    if (readyDocs.length === 0 || streaming) return;
    const targetIds = selectedDocIds.length > 0 ? selectedDocIds : [readyDocs[0].documentId];
    if (selectedDocIds.length === 0) {
      await applyDocIds(targetIds);
    }
    void sendQuestion("Summarise this file", targetIds);
  }

  const readyDocs = documents.filter((d) => d.status === "READY");
  const attachedDocs = readyDocs.filter((d) => selectedDocIds.includes(d.documentId));

  const lastAssistantId = (() => {
    for (let i = messages.length - 1; i >= 0; i--) {
      if (messages[i].role === "assistant") return messages[i].messageId;
    }
    return null;
  })();

  return (
    <div className="workspace-grid">
      <ChatHistory
        chats={chats}
        documents={documents}
        activeChatId={activeChatId}
        selectedDocIds={selectedDocIds}
        usage={usage}
        theme={theme}
        mobileOpen={mobileSidebarOpen}
        onCloseMobile={() => setMobileSidebarOpen(false)}
        onToggleTheme={onToggleTheme}
        onSignOut={onSignOut}
        onSelectChat={handleSelectChat}
        onNewChat={() => void handleNewChat()}
        onDeleteChat={(id) => void handleDeleteChat(id)}
        onToggleDoc={(docId) => void handleToggleDoc(docId)}
        onClearDocs={() => void applyDocIds([])}
        onUploaded={(doc) => void handleFileUploadedInChat(doc)}
        onUploadError={setError}
      />

      <main className="chat-main">
        <div className="mobile-chat-bar">
          <button
            type="button"
            className="mobile-menu-btn"
            onClick={() => setMobileSidebarOpen(true)}
            aria-label="Open sidebar"
          >
            ☰
          </button>
          <span className="wordmark">QuickAnswer</span>
          <button type="button" className="btn btn-ghost" onClick={() => void handleNewChat()}>
            + New
          </button>
        </div>

        <div className="chat-scroll">
          <div className="chat-column">
            {health && !health.groqConfigured && !health.geminiConfigured && (
              <div className="warn-banner">
                API key setup needed in <code>.env</code>: configure{" "}
                <strong>GROQ_API_KEY</strong> or <strong>GEMINI_API_KEY</strong>.
              </div>
            )}

            {error && <div className="error-banner">{error}</div>}

            {messages.length === 0 ? (
              <section className="empty-state">
                <span className="empty-wordmark wordmark">QuickAnswer</span>
                <h1 className="empty-heading">
                  Ask anything, or attach a file and ask about it.
                </h1>
                <p className="empty-sub">
                  {attachedDocs.length > 0
                    ? `Using ${attachedDocs.map((d) => d.filename).join(", ")} with grounded page citations.`
                    : "Your calm notebook for local document RAG and sourced web answers."}
                </p>

                <div className="suggestion-grid">
                  <button
                    type="button"
                    className="suggestion-card"
                    onClick={() => fillComposerPrompt("Explain a topic simply: ", false)}
                  >
                    <span className="suggestion-card-title">Explain a topic simply</span>
                    <span className="suggestion-card-hint">Clear explanation in plain language</span>
                  </button>

                  <button
                    type="button"
                    className="suggestion-card"
                    onClick={() => fillComposerPrompt("Latest news on ", false)}
                  >
                    <span className="suggestion-card-title">Latest news on…</span>
                    <span className="suggestion-card-hint">Search the web with inline links</span>
                  </button>

                  {readyDocs.length > 0 && (
                    <>
                      <button
                        type="button"
                        className="suggestion-card"
                        onClick={() => void handleSuggestionSummarise()}
                      >
                        <span className="suggestion-card-title">Summarise this file</span>
                        <span className="suggestion-card-hint">
                          {attachedDocs[0]?.filename || readyDocs[0].filename}
                        </span>
                      </button>

                      <button
                        type="button"
                        className="suggestion-card"
                        onClick={() => fillComposerPrompt("Key points from ", true)}
                      >
                        <span className="suggestion-card-title">Key points from…</span>
                        <span className="suggestion-card-hint">
                          Cited takeaways from your attached file
                        </span>
                      </button>
                    </>
                  )}
                </div>
              </section>
            ) : (
              <div className="messages-list">
                {messages.map((msg) => (
                  <MessageBubble
                    key={msg.messageId}
                    message={msg}
                    isStreaming={streaming && msg.messageId === lastAssistantId}
                    slowWaiting={slowWaiting && msg.messageId === lastAssistantId}
                    onRetry={(q) => void sendQuestion(q)}
                  />
                ))}
                <div ref={messagesEndRef} />
              </div>
            )}
          </div>
        </div>

        <div className="chat-composer">
          <div className="chat-column">
            {attachedDocs.length > 0 && (
              <div className="composer-chips">
                {attachedDocs.map((d) => (
                  <span key={d.documentId} className="composer-chip">
                    <span>{d.filename}</span>
                    <button
                      type="button"
                      className="composer-chip-remove"
                      aria-label={`Detach ${d.filename}`}
                      onClick={() => void handleToggleDoc(d.documentId)}
                    >
                      ×
                    </button>
                  </span>
                ))}
                <button
                  type="button"
                  className="btn btn-ghost"
                  disabled={streaming}
                  onClick={() =>
                    void sendQuestion("Generate a detailed summary report of the attached files.")
                  }
                >
                  Generate report
                </button>
              </div>
            )}

            <div className="composer-box-wrap">
              {attachOpen && (
                <div className="attach-popover" role="dialog" aria-label="Attach files">
                  <div className="attach-popover-title">Attach ready files</div>
                  <div className="attach-popover-list">
                    {readyDocs.length === 0 ? (
                      <div className="sidebar-empty">No ready files yet. Upload one below.</div>
                    ) : (
                      readyDocs.map((doc) => {
                        const checked = selectedDocIds.includes(doc.documentId);
                        return (
                          <button
                            key={doc.documentId}
                            type="button"
                            className={`sidebar-file-item ${checked ? "is-selected" : ""}`}
                            onClick={() => void handleToggleDoc(doc.documentId)}
                          >
                            <span className="status-dot is-ready" aria-hidden="true" />
                            <span className="sidebar-file-name">{doc.filename}</span>
                            {checked && <span className="sidebar-file-check">✓</span>}
                          </button>
                        );
                      })
                    )}
                  </div>
                  <UploadButton
                    compact
                    label="Upload new file"
                    onUploaded={(doc) => {
                      void handleFileUploadedInChat(doc);
                      setAttachOpen(false);
                    }}
                    onError={setError}
                  />
                </div>
              )}

              <form
                className="composer-box"
                onSubmit={(e) => {
                  e.preventDefault();
                  void sendQuestion(question);
                }}
              >
                <button
                  type="button"
                  className="composer-attach-btn"
                  aria-label="Attach files"
                  aria-expanded={attachOpen}
                  onClick={() => setAttachOpen((prev) => !prev)}
                  title="Attach or upload files"
                >
                  +
                </button>

                <textarea
                  ref={textareaRef}
                  rows={1}
                  className="composer-textarea"
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.shiftKey) {
                      e.preventDefault();
                      if (!streaming && question.trim()) {
                        void sendQuestion(question);
                      }
                    }
                  }}
                  placeholder={
                    attachedDocs.length > 0
                      ? `Ask about ${attachedDocs.length} attached file${attachedDocs.length > 1 ? "s" : ""}…`
                      : "Ask anything…"
                  }
                />

                {streaming ? (
                  <button
                    type="button"
                    className="composer-stop-btn"
                    onClick={handleStopStreaming}
                    aria-label="Stop generating"
                  >
                    ■ Stop
                  </button>
                ) : (
                  <button
                    type="submit"
                    className="composer-send-btn"
                    disabled={!question.trim()}
                    aria-label="Send message"
                  >
                    ↑
                  </button>
                )}
              </form>
            </div>

            <div className="composer-footer-hint">
              <span>Enter to send · Shift+Enter for new line</span>
              {streaming && <span>Streaming response…</span>}
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}
