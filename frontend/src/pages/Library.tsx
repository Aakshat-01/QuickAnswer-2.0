import { useCallback, useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { DocStatusBadge } from "../components/DocStatusBadge";
import { UploadButton } from "../components/UploadButton";
import { api } from "../services/api";
import type { DocumentItem } from "../types";

export function LibraryPage() {
  const navigate = useNavigate();
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);

  const loadDocuments = useCallback(async () => {
    try {
      setError(null);
      const data = await api.listDocuments();
      setDocuments(data.documents);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load files.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadDocuments();
  }, [loadDocuments]);

  async function handleDelete(documentId: string) {
    try {
      setError(null);
      await api.deleteDocument(documentId);
      setConfirmDeleteId(null);
      await loadDocuments();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete file.");
    }
  }

  return (
    <div className="container">
      <div className="page-header">
        <div>
          <h2 className="page-title wordmark">Files &amp; Knowledge Base</h2>
          <p className="page-sub">
            Upload PDF, DOCX, XLSX, CSV, HTML, Markdown, code, or text files (≤10 MB) for RAG Q&amp;A.
          </p>
        </div>
        <UploadButton onUploaded={() => void loadDocuments()} onError={setError} />
      </div>

      {error && <div className="error-banner">{error}</div>}

      <div className="card">
        {loading ? (
          <p className="muted-copy">Loading your files...</p>
        ) : documents.length === 0 ? (
          <p className="muted-copy">
            No files uploaded yet. Upload any document or code file above, or chat in Web Mode.
          </p>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>File</th>
                  <th>Type</th>
                  <th>Sections</th>
                  <th>Chunks</th>
                  <th>Status</th>
                  <th>Uploaded</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {documents.map((doc) => (
                  <tr key={doc.documentId}>
                    <td className="data-table-file">
                      {doc.filename}
                      {doc.error && <div className="data-table-error">{doc.error}</div>}
                    </td>
                    <td className="data-table-type">{doc.fileType}</td>
                    <td>{doc.pages || "—"}</td>
                    <td>{doc.chunkCount || "—"}</td>
                    <td>
                      <DocStatusBadge status={doc.status} />
                    </td>
                    <td className="data-table-muted">
                      {new Date(doc.createdAt).toLocaleDateString()}
                    </td>
                    <td>
                      <div className="table-actions">
                        <button
                          type="button"
                          className="btn"
                          disabled={doc.status !== "READY"}
                          onClick={() => navigate(`/chat?doc=${encodeURIComponent(doc.documentId)}`)}
                        >
                          Chat
                        </button>
                        {confirmDeleteId === doc.documentId ? (
                          <>
                            <button
                              type="button"
                              className="btn btn-danger"
                              onClick={() => void handleDelete(doc.documentId)}
                            >
                              Confirm Delete
                            </button>
                            <button
                              type="button"
                              className="btn"
                              onClick={() => setConfirmDeleteId(null)}
                            >
                              Cancel
                            </button>
                          </>
                        ) : (
                          <button
                            type="button"
                            className="btn btn-danger"
                            onClick={() => setConfirmDeleteId(doc.documentId)}
                          >
                            Delete
                          </button>
                        )}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
