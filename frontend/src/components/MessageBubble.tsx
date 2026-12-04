import { useState } from "react";
import ReactMarkdown from "react-markdown";
import { Link } from "react-router-dom";
import type { MessageItem } from "../types";
import { CitationChip } from "./CitationChip";

interface Props {
  message: MessageItem;
  isStreaming?: boolean;
  slowWaiting?: boolean;
  onRetry?: (question: string) => void;
}

function formatRelativeTime(iso: string): string {
  const ts = Date.parse(iso);
  if (Number.isNaN(ts)) return "";
  const diffSec = Math.max(0, Math.floor((Date.now() - ts) / 1000));
  if (diffSec < 45) return "just now";
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffHr = Math.floor(diffMin / 60);
  if (diffHr < 24) return `${diffHr}h ago`;
  const diffDays = Math.floor(diffHr / 24);
  if (diffDays < 7) return `${diffDays}d ago`;
  return new Date(ts).toLocaleDateString();
}

function formatAgentLabel(message: MessageItem): string | null {
  const route = (message.agentRoute || message.agentUsed || "").toUpperCase();
  if (!route) return null;

  if (route === "DOC_QA" || route === "RAG") {
    const first = message.citations?.[0];
    if (first?.page != null) return `from your files · page ${first.page}`;
    if (first?.section) return `from your files · ${first.section}`;
    return "from your files";
  }
  if (route === "WEB_SEARCH" || route === "WEB") return "from the web";
  if (route === "REPORT") return "report";
  if (route === "DIRECT") return "direct reply";
  return route.toLowerCase();
}

export function MessageBubble({
  message,
  isStreaming = false,
  slowWaiting = false,
  onRetry,
}: Props) {
  const [copied, setCopied] = useState(false);
  const isUser = message.role === "user";
  const relTime = formatRelativeTime(message.createdAt);

  async function handleCopy() {
    if (!message.text) return;
    try {
      await navigator.clipboard.writeText(message.text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard unavailable in restricted context
    }
  }

  if (isUser) {
    return (
      <div className="msg-row is-user">
        <div className="msg-bubble-user">{message.text}</div>
        {relTime && <div className="msg-meta-row">{relTime}</div>}
      </div>
    );
  }

  const routeLabel = formatAgentLabel(message);
  const showTyping = isStreaming && !message.text;
  const isReport = (message.agentRoute || message.agentUsed || "").toUpperCase() === "REPORT";

  return (
    <div className="msg-row is-assistant">
      <div className="msg-assistant">
        {(routeLabel || message.text) && (
          <div className="msg-assistant-top">
            <span className="msg-route-label">
              {routeLabel || ""}
              {routeLabel && message.latencyMs
                ? ` · ${(message.latencyMs / 1000).toFixed(1)}s`
                : ""}
            </span>
            {message.text && (
              <button
                type="button"
                className={`msg-copy-btn ${copied ? "is-copied" : ""}`}
                onClick={() => void handleCopy()}
                aria-label="Copy response"
              >
                {copied ? "Copied" : "Copy"}
              </button>
            )}
          </div>
        )}

        {showTyping ? (
          <div className="typing-wrap" role="status" aria-live="polite">
            <div className="typing-row">
              <span className="typing-dots" aria-hidden="true">
                <span />
                <span />
                <span />
              </span>
              <span>Thinking…</span>
            </div>
            {slowWaiting && (
              <div className="typing-slow-note">
                Still working — the first answer can take a few seconds
              </div>
            )}
          </div>
        ) : (
          <div className="msg-markdown">
            <ReactMarkdown>{message.text || ""}</ReactMarkdown>
          </div>
        )}

        {message.citations && message.citations.length > 0 && (
          <div className="msg-citations">
            {message.citations.map((c) => (
              <CitationChip key={`${c.index}-${c.chunkId || c.url || ""}`} citation={c} />
            ))}
          </div>
        )}

        {!showTyping && (relTime || isReport) && (
          <div className="msg-meta-row">
            {relTime && <span>{relTime}</span>}
            {isReport && (
              <Link
                to="/report"
                className="msg-report-link"
                state={{ markdown: message.text, citations: message.citations }}
              >
                Open in Report View →
              </Link>
            )}
          </div>
        )}

        {message.retryable && onRetry && message.originalQuestion && (
          <div className="msg-drop-row">
            <span>Connection dropped before completion.</span>
            <button
              type="button"
              className="btn"
              onClick={() => onRetry(message.originalQuestion!)}
            >
              Retry
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
