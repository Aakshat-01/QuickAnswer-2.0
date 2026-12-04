import { useState } from "react";
import type { Citation } from "../types";

export function CitationChip({ citation }: { citation: Citation }) {
  const [expanded, setExpanded] = useState(false);

  const loc = citation.section || (citation.page != null ? `p.${citation.page}` : "Source");
  const label = citation.url
    ? `[${citation.index}] ${citation.title || "Web"}`
    : citation.filename
    ? `[${citation.index}] ${citation.filename} · ${loc}`
    : `[${citation.index}] ${loc}`;

  return (
    <span className="citation-wrap">
      <button
        type="button"
        className="citation-chip"
        aria-expanded={expanded}
        onClick={() => setExpanded((prev) => !prev)}
      >
        {label}
      </button>
      {expanded && (
        <div className="citation-detail" role="region" aria-label={`Citation ${citation.index}`}>
          {(citation.filename || citation.section || citation.page != null) && (
            <div className="citation-detail-header">
              {citation.filename ? `${citation.filename} — ` : ""}
              {citation.section || (citation.page != null ? `Page ${citation.page}` : "")}
              {citation.score != null ? ` · similarity ${citation.score.toFixed(2)}` : ""}
            </div>
          )}
          {citation.url && (
            <div className="citation-detail-url">
              <a href={citation.url} target="_blank" rel="noreferrer">
                {citation.title || citation.url}
              </a>
            </div>
          )}
          <div>{citation.excerpt}</div>
        </div>
      )}
    </span>
  );
}
