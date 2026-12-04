import type { DocumentStatus } from "../types";

export function DocStatusBadge({ status }: { status: DocumentStatus | string }) {
  const normalized = status.toUpperCase();
  const cls =
    normalized === "READY"
      ? "badge badge-ready"
      : normalized === "FAILED"
      ? "badge badge-failed"
      : "badge badge-processing";

  return <span className={cls}>{normalized}</span>;
}
