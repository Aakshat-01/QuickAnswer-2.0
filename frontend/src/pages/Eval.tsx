import { useCallback, useEffect, useState } from "react";
import { api } from "../services/api";
import type { EvalRunResult } from "../types";

export function EvalPage() {
  const [evalRun, setEvalRun] = useState<EvalRunResult | null>(null);
  const [loading, setLoading] = useState(true);
  const [triggering, setTriggering] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fetchLatest = useCallback(async () => {
    try {
      setError(null);
      setEvalRun(await api.getEvalRun("latest"));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to load evaluation results.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void fetchLatest();
  }, [fetchLatest]);

  async function handleRunEval() {
    try {
      setError(null);
      setTriggering(true);
      const { runId } = await api.triggerEval("v1");
      setEvalRun(await api.getEvalRun(runId));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to trigger evaluation.");
    } finally {
      setTriggering(false);
    }
  }

  return (
    <div className="container">
      <div className="page-header">
        <div>
          <h2 className="page-title wordmark">Evaluation Dashboard (Owner Only)</h2>
          <p className="page-sub">30-question gold dataset metrics measured from real runs.</p>
        </div>
        <div className="page-actions">
          <button type="button" className="btn" onClick={() => void fetchLatest()}>
            Refresh
          </button>
          <button
            type="button"
            className="btn btn-primary"
            disabled={triggering}
            onClick={() => void handleRunEval()}
          >
            {triggering ? "Starting..." : "Run Eval"}
          </button>
        </div>
      </div>

      {error && <div className="error-banner">{error}</div>}

      {loading ? (
        <div className="card">Loading evaluation run...</div>
      ) : !evalRun ? (
        <div className="card">No evaluation runs recorded yet.</div>
      ) : (
        <>
          <div className="card eval-summary-card">
            <div>
              Run <code>{evalRun.runId}</code> · Status: <strong>{evalRun.status}</strong> · Dataset:{" "}
              {evalRun.datasetVersion}
            </div>
            {evalRun.metrics && (
              <div className="table-scroll eval-metrics-table">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Recall@5</th>
                      <th>Citation Accuracy</th>
                      <th>Groundedness</th>
                      <th>Refusal Accuracy</th>
                      <th>p50 Latency</th>
                      <th>p95 Latency</th>
                      <th>Would-be Cost / Query</th>
                      <th>Actual Bill</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td>{(evalRun.metrics.retrievalRecallAt5 * 100).toFixed(1)}%</td>
                      <td>{(evalRun.metrics.citationAccuracy * 100).toFixed(1)}%</td>
                      <td>{(evalRun.metrics.groundedness * 100).toFixed(1)}%</td>
                      <td>{(evalRun.metrics.refusalAccuracy * 100).toFixed(1)}%</td>
                      <td>{evalRun.metrics.p50LatencyMs} ms</td>
                      <td>{evalRun.metrics.p95LatencyMs} ms</td>
                      <td>${evalRun.metrics.avgWouldBeCostUsd.toFixed(5)}</td>
                      <td>₹0 (Free Tier)</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            )}
          </div>

          <div className="card">
            <h3 className="page-title">Per-Question Results</h3>
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Document</th>
                    <th>Type</th>
                    <th>Question</th>
                    <th>Latency</th>
                    <th>Result</th>
                  </tr>
                </thead>
                <tbody>
                  {evalRun.perQuestion.map((q, idx) => (
                    <tr key={idx}>
                      <td>{q.document}</td>
                      <td>{q.type}</td>
                      <td>{q.question}</td>
                      <td>{q.latencyMs} ms</td>
                      <td>
                        <span className={`badge ${q.passed ? "badge-ready" : "badge-failed"}`}>
                          {q.passed ? "PASS" : "FAIL"}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
