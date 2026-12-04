import ReactMarkdown from "react-markdown";
import { Link, useLocation } from "react-router-dom";
import { CitationChip } from "../components/CitationChip";
import type { Citation } from "../types";

interface LocationState {
  markdown?: string;
  citations?: Citation[];
}

export function ReportPage() {
  const location = useLocation();
  const state = (location.state as LocationState | null) || {};
  const markdown = state.markdown || "";
  const citations = state.citations || [];

  function handleDownloadMarkdown() {
    const blob = new Blob([markdown], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `quickanswer-report-${new Date().toISOString().slice(0, 10)}.md`;
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="container">
      <div className="page-header no-print">
        <Link to="/chat" className="btn">
          ← Back to Chat
        </Link>
        {markdown && (
          <div className="page-actions">
            <button type="button" className="btn btn-primary" onClick={handleDownloadMarkdown}>
              Download Markdown (.md)
            </button>
            <button type="button" className="btn" onClick={() => window.print()}>
              Print / Save PDF
            </button>
          </div>
        )}
      </div>

      <div className="card">
        {!markdown ? (
          <p className="muted-copy">
            No report selected yet. Ask QuickAnswer to summarize or generate a report in Chat, then
            click &ldquo;Open in Report View&rdquo;.
          </p>
        ) : (
          <>
            <div className="msg-markdown">
              <ReactMarkdown>{markdown}</ReactMarkdown>
            </div>
            {citations.length > 0 && (
              <div className="report-refs">
                <strong>Referenced Pages:</strong>
                <div className="report-refs-chips">
                  {citations.map((c) => (
                    <CitationChip key={c.index} citation={c} />
                  ))}
                </div>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}
