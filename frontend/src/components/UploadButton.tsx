import { useEffect, useRef, useState } from "react";
import { api, uploadFileToBackend } from "../services/api";
import type { DocumentItem } from "../types";

const MAX_BYTES = 10 * 1024 * 1024;
const POLL_MS = 1500;
const BLOCKED_EXTS = new Set([
  "exe",
  "dll",
  "so",
  "dylib",
  "png",
  "jpg",
  "jpeg",
  "gif",
  "webp",
  "mp3",
  "mp4",
  "mov",
  "zip",
  "tar",
  "gz",
  "7z",
  "rar",
]);

interface Props {
  onUploaded: (doc?: DocumentItem) => void;
  onError: (message: string) => void;
  label?: string;
  compact?: boolean;
}

export function UploadButton({
  onUploaded,
  onError,
  label = "Upload File",
  compact = false,
}: Props) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const pollTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [pollingDocId, setPollingDocId] = useState<string | null>(null);

  useEffect(() => {
    return () => {
      if (pollTimerRef.current) clearInterval(pollTimerRef.current);
    };
  }, []);

  function startPolling(documentId: string) {
    setPollingDocId(documentId);
    if (pollTimerRef.current) clearInterval(pollTimerRef.current);

    pollTimerRef.current = setInterval(async () => {
      try {
        const doc: DocumentItem = await api.getDocument(documentId);
        if (doc.status === "READY" || doc.status === "FAILED") {
          if (pollTimerRef.current) clearInterval(pollTimerRef.current);
          pollTimerRef.current = null;
          setPollingDocId(null);
          onUploaded(doc);
          if (doc.status === "FAILED" && doc.error) {
            onError(`File processing failed: ${doc.error}`);
          }
        }
      } catch (err) {
        if (pollTimerRef.current) clearInterval(pollTimerRef.current);
        pollTimerRef.current = null;
        setPollingDocId(null);
        onError(err instanceof Error ? err.message : "Failed to check file status.");
      }
    }, POLL_MS);
  }

  async function handleFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;

    const ext = file.name.split(".").pop()?.toLowerCase() || "";
    if (BLOCKED_EXTS.has(ext)) {
      onError(
        `Unsupported binary file (.${ext}). Upload PDF, DOCX, XLSX, CSV, HTML, code, or text files.`
      );
      return;
    }
    if (file.size <= 0 || file.size > MAX_BYTES) {
      onError("File size must be between 1 byte and 10 MB.");
      return;
    }

    try {
      setUploading(true);
      setProgress(0);
      const doc = await uploadFileToBackend(file, setProgress);
      onUploaded(doc);
      if (doc.status !== "READY" && doc.status !== "FAILED") {
        startPolling(doc.documentId);
      }
    } catch (err) {
      onError(err instanceof Error ? err.message : "File upload failed.");
    } finally {
      setUploading(false);
    }
  }

  return (
    <div className="upload-inline">
      <input
        ref={inputRef}
        type="file"
        className="upload-hidden-input"
        onChange={handleFileChange}
        data-testid="file-upload-input"
      />
      <button
        type="button"
        className={compact ? "btn" : "btn btn-primary"}
        disabled={uploading}
        onClick={() => inputRef.current?.click()}
        title="Upload PDF, DOCX, XLSX, CSV, Markdown, Code, or Text"
      >
        {uploading ? `Uploading ${progress}%...` : label}
      </button>
      {pollingDocId && <span className="upload-status-text">Indexing...</span>}
    </div>
  );
}
