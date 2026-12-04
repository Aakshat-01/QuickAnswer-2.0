import { getIdToken, refreshAccessToken } from "./auth";
import type {
  ChatItem,
  DocumentItem,
  EvalRunResult,
  HealthInfo,
  MessageItem,
  UsageInfo,
} from "../types";

const API_BASE = (import.meta.env.VITE_API_URL || import.meta.env.VITE_API_BASE_URL || "").replace(
  /\/+$/,
  ""
);

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function request<T>(path: string, init: RequestInit = {}, retryOn401 = true): Promise<T> {
  const token = await getIdToken();
  const headers = new Headers(init.headers || {});
  if (!headers.has("Content-Type") && init.body && !(init.body instanceof FormData)) {
    headers.set("Content-Type", "application/json");
  }
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }

  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, { ...init, headers });
  } catch {
    throw new ApiError("Network error: unable to reach QuickAnswer server.", 0);
  }

  if (res.status === 401 && retryOn401) {
    const newToken = await refreshAccessToken();
    if (newToken) {
      return request<T>(path, init, false);
    }
  }

  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.error) message = data.error;
      else if (data?.message) message = data.message;
    } catch {
      // Keep friendly status fallback
    }
    throw new ApiError(message, res.status);
  }

  return (await res.json()) as T;
}

export const api = {
  getHealth() {
    return request<HealthInfo>("/api/health");
  },

  listDocuments() {
    return request<{ documents: DocumentItem[] }>("/api/documents");
  },

  getDocument(documentId: string) {
    return request<DocumentItem>(`/api/documents/${encodeURIComponent(documentId)}`);
  },

  deleteDocument(documentId: string) {
    return request<{ deleted: boolean }>(`/api/documents/${encodeURIComponent(documentId)}`, {
      method: "DELETE",
    });
  },

  createChat(documentIds: string | string[] | null) {
    const body = Array.isArray(documentIds)
      ? { documentIds }
      : { documentId: documentIds };
    return request<{ chatId: string }>("/api/chats", {
      method: "POST",
      body: JSON.stringify(body),
    });
  },

  updateChatFiles(chatId: string, documentIds: string[]) {
    return request<ChatItem>(`/api/chats/${encodeURIComponent(chatId)}`, {
      method: "PATCH",
      body: JSON.stringify({ documentIds }),
    });
  },

  listChats(documentId?: string) {
    const query = documentId ? `?documentId=${encodeURIComponent(documentId)}` : "";
    return request<{ chats: ChatItem[] }>(`/api/chats${query}`);
  },

  listMessages(chatId: string) {
    return request<{ messages: MessageItem[] }>(
      `/api/chats/${encodeURIComponent(chatId)}/messages`
    );
  },

  deleteChat(chatId: string) {
    return request<{ deleted: boolean }>(`/api/chats/${encodeURIComponent(chatId)}`, {
      method: "DELETE",
    });
  },

  getUsage() {
    return request<UsageInfo>("/api/usage");
  },

  triggerEval(datasetVersion = "v1") {
    return request<{ runId: string; status: string }>("/api/eval/run", {
      method: "POST",
      body: JSON.stringify({ datasetVersion }),
    });
  },

  getEvalRun(runId = "latest") {
    return request<EvalRunResult>(`/api/eval/runs/${encodeURIComponent(runId)}`);
  },
};

export async function uploadFileToBackend(
  file: File,
  onProgress: (percent: number) => void
): Promise<DocumentItem> {
  const token = await getIdToken();
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_BASE}/api/documents/upload`, true);
    if (token) {
      xhr.setRequestHeader("Authorization", `Bearer ${token}`);
    }

    xhr.upload.onprogress = (evt) => {
      if (evt.lengthComputable && evt.total > 0) {
        onProgress(Math.round((evt.loaded / evt.total) * 100));
      }
    };

    xhr.onload = () => {
      try {
        const body = JSON.parse(xhr.responseText || "{}");
        if (xhr.status >= 200 && xhr.status < 300) {
          onProgress(100);
          resolve(body as DocumentItem);
        } else {
          reject(new Error(body.error || `Upload failed (${xhr.status}).`));
        }
      } catch {
        reject(new Error(`Upload failed (${xhr.status}).`));
      }
    };

    xhr.onerror = () => reject(new Error("Upload interrupted by a network error."));
    const formData = new FormData();
    formData.append("file", file);
    xhr.send(formData);
  });
}
