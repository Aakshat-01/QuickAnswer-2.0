import { Link } from "react-router-dom";
import type { ThemeMode } from "../App";
import { getStoredUser } from "../services/auth";
import type { ChatItem, DocumentItem, UsageInfo } from "../types";
import { UploadButton } from "./UploadButton";

interface Props {
  chats: ChatItem[];
  documents: DocumentItem[];
  activeChatId: string | null;
  selectedDocIds: string[];
  usage: UsageInfo | null;
  theme: ThemeMode;
  mobileOpen: boolean;
  onCloseMobile: () => void;
  onToggleTheme: () => void;
  onSignOut: () => void;
  onSelectChat: (chat: ChatItem) => void;
  onNewChat: () => void;
  onDeleteChat: (chatId: string) => void;
  onToggleDoc: (docId: string) => void;
  onClearDocs: () => void;
  onUploaded: (doc?: DocumentItem) => void;
  onUploadError: (msg: string) => void;
}

function statusDotClass(status: string): string {
  const s = status.toUpperCase();
  if (s === "READY") return "status-dot is-ready";
  if (s === "FAILED") return "status-dot is-failed";
  return "status-dot is-processing";
}

export function ChatHistory({
  chats,
  documents,
  activeChatId,
  selectedDocIds,
  usage,
  theme,
  mobileOpen,
  onCloseMobile,
  onToggleTheme,
  onSignOut,
  onSelectChat,
  onNewChat,
  onDeleteChat,
  onToggleDoc,
  onClearDocs,
  onUploaded,
  onUploadError,
}: Props) {
  const user = getStoredUser();

  return (
    <>
      <div
        className={`sidebar-backdrop ${mobileOpen ? "is-open" : ""}`}
        onClick={onCloseMobile}
        aria-hidden="true"
      />
      <aside className={`sidebar ${mobileOpen ? "is-open" : ""}`} aria-label="Workspace sidebar">
        <div className="sidebar-header">
          <Link to="/chat" className="sidebar-brand wordmark" onClick={onCloseMobile}>
            QuickAnswer
          </Link>
          <div className="sidebar-nav-links">
            <Link to="/library">Files</Link>
            <Link to="/report">Report</Link>
            <button
              type="button"
              className="btn btn-ghost sidebar-close-btn"
              onClick={onCloseMobile}
              aria-label="Close sidebar"
            >
              ✕
            </button>
          </div>
        </div>

        <button
          type="button"
          className="btn sidebar-new-btn"
          onClick={() => {
            onNewChat();
            onCloseMobile();
          }}
        >
          + New Chat
        </button>

        <section className="sidebar-section">
          <div className="sidebar-section-header">
            <span className="sidebar-section-title">Chats</span>
          </div>
          {chats.length === 0 ? (
            <div className="sidebar-empty">No conversations yet.</div>
          ) : (
            chats.map((chat) => {
              const active = chat.chatId === activeChatId;
              return (
                <div
                  key={chat.chatId}
                  className={`sidebar-chat-row ${active ? "is-active" : ""}`}
                >
                  <button
                    type="button"
                    className="sidebar-chat-item"
                    onClick={() => {
                      onSelectChat(chat);
                      onCloseMobile();
                    }}
                    title={chat.title}
                  >
                    <div className="sidebar-chat-title">{chat.title}</div>
                  </button>
                  <button
                    type="button"
                    className="sidebar-chat-delete"
                    aria-label={`Delete chat ${chat.title}`}
                    onClick={() => onDeleteChat(chat.chatId)}
                  >
                    ✕
                  </button>
                </div>
              );
            })
          )}
        </section>

        <section className="sidebar-section">
          <div className="sidebar-section-header">
            <span className="sidebar-section-title">
              Files {selectedDocIds.length > 0 ? `(${selectedDocIds.length})` : ""}
            </span>
            {selectedDocIds.length > 0 ? (
              <button type="button" className="sidebar-link-action" onClick={onClearDocs}>
                Clear
              </button>
            ) : (
              <Link to="/library" className="sidebar-link-action">
                Manage
              </Link>
            )}
          </div>

          <div className="sidebar-files-list">
            {documents.length === 0 ? (
              <div className="sidebar-empty">No files uploaded yet.</div>
            ) : (
              documents.map((doc) => {
                const checked = selectedDocIds.includes(doc.documentId);
                const ready = doc.status === "READY";
                return (
                  <button
                    key={doc.documentId}
                    type="button"
                    disabled={!ready}
                    className={`sidebar-file-item ${checked ? "is-selected" : ""}`}
                    onClick={() => onToggleDoc(doc.documentId)}
                    title={`${doc.filename} (${doc.status})`}
                  >
                    <span className={statusDotClass(doc.status)} aria-hidden="true" />
                    <span className="sidebar-file-name">{doc.filename}</span>
                    {checked && <span className="sidebar-file-check">✓</span>}
                  </button>
                );
              })
            )}
          </div>

          <UploadButton
            compact
            label="+ Upload file"
            onUploaded={onUploaded}
            onError={onUploadError}
          />
        </section>

        <footer className="sidebar-footer">
          <div className="sidebar-user-row">
            <span className="sidebar-user-name">{user ? user.name || user.email : "Signed in"}</span>
            {usage && (
              <span>
                {usage.questionsToday}/{usage.dailyCap} today
              </span>
            )}
          </div>
          <div className="sidebar-footer-actions">
            <button
              type="button"
              className="theme-toggle-btn"
              onClick={onToggleTheme}
              aria-label="Toggle dark mode"
            >
              {theme === "dark" ? "☀ Light" : "☾ Dark"}
            </button>
            <button type="button" className="sidebar-logout-btn" onClick={onSignOut}>
              Sign out
            </button>
          </div>
        </footer>
      </aside>
    </>
  );
}
