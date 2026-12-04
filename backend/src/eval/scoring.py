"""Evaluation scoring functions for QuickAnswer 2.0."""

from __future__ import annotations

import json
import math
from typing import Sequence

from shared.llm import LLMClient
from shared.models import EvalMetrics, EvalPerQuestionResult

_REFUSAL_PHRASES = (
    "does not contain",
    "doesn't contain",
    "does not cover",
    "doesn't cover",
    "could not find",
    "couldn't find",
    "not mentioned",
    "no information",
    "not enough information",
    "not provided",
    "cannot answer",
    "can't answer",
    "no relevant information",
    "not in the document",
)


def is_refusal(answer: str) -> bool:
    """Deterministic refusal check for unanswerable questions (no LLM judge needed)."""
    lower = answer.lower().strip()
    if not lower:
        return True
    return any(phrase in lower for phrase in _REFUSAL_PHRASES)


def compute_recall_at_5(expected_pages: Sequence[int], retrieved_pages: Sequence[int]) -> bool:
    """True when at least one expected page appears in the top-5 retrieved pages."""
    if not expected_pages:
        return True
    expected = set(expected_pages)
    return any(p in expected for p in retrieved_pages[:5])


def compute_citation_accuracy(expected_pages: Sequence[int], cited_pages: Sequence[int]) -> float:
    """Fraction of cited pages that match an expected page."""
    if not cited_pages:
        return 0.0
    expected = set(expected_pages)
    hits = sum(1 for p in cited_pages if p in expected)
    return round(hits / len(cited_pages), 4)


def judge_groundedness(
    question: str,
    answer: str,
    cited_excerpts: list[str],
    llm_client: LLMClient,
    answerer_provider: str = "groq",
) -> int:
    """Use a DIFFERENT provider than the answerer to judge groundedness (0 or 1)."""
    if not cited_excerpts:
        return 0
    judge_provider = "gemini" if answerer_provider == "groq" else "groq"
    prompt = (
        "You are an impartial fact-checker. Decide whether EVERY factual claim in the answer "
        "is supported by the cited excerpts.\n"
        'Return strict JSON: {"grounded": 1} or {"grounded": 0}.\n\n'
        f"Question: {question}\n\n"
        f"Answer: {answer}\n\n"
        f"Cited excerpts:\n" + "\n---\n".join(cited_excerpts)
    )
    try:
        res = llm_client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=40,
            provider_override=judge_provider,
            response_format_json=True,
        )
        data = json.loads(res.text)
        return 1 if int(data.get("grounded", 0)) == 1 else 0
    except Exception:
        return 0


def percentile(values: list[int], pct: float) -> float:
    """Compute linear-interpolated percentile over a list of numeric latencies."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(ordered[low])
    frac = rank - low
    return round(ordered[low] + frac * (ordered[high] - ordered[low]), 2)


def aggregate_metrics(results: list[EvalPerQuestionResult]) -> EvalMetrics:
    """Aggregate per-question evaluation outcomes into summary V1 metrics."""
    factual = [r for r in results if r.type == "factual"]
    unanswerable = [r for r in results if r.type == "unanswerable"]
    grounded_items = [r for r in results if r.groundedness is not None]

    recall_at_5 = (
        round(sum(1 for r in factual if r.recallHit) / len(factual), 4)
        if factual
        else 0.0
    )
    citation_vals = [r.citationAccuracy for r in factual if r.citationAccuracy is not None]
    citation_accuracy = (
        round(sum(citation_vals) / len(citation_vals), 4)
        if citation_vals
        else 0.0
    )
    groundedness = (
        round(sum(int(r.groundedness or 0) for r in grounded_items) / len(grounded_items), 4)
        if grounded_items
        else 0.0
    )
    refusal_accuracy = (
        round(sum(1 for r in unanswerable if r.refusalCorrect) / len(unanswerable), 4)
        if unanswerable
        else 0.0
    )

    latencies = [r.latencyMs for r in results]
    avg_cost = (
        round(sum(r.wouldBeCostUsd for r in results) / len(results), 6)
        if results
        else 0.0
    )

    return EvalMetrics(
        retrievalRecallAt5=recall_at_5,
        citationAccuracy=citation_accuracy,
        groundedness=groundedness,
        refusalAccuracy=refusal_accuracy,
        p50LatencyMs=percentile(latencies, 50),
        p95LatencyMs=percentile(latencies, 95),
        avgWouldBeCostUsd=avg_cost,
        actualCostInr=0.0,
        totalQuestions=len(results),
    )
