"""Evaluation runner (callable from FastAPI BackgroundTasks or `python -m eval.handler --local`)."""

from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import numpy as np

from chat.graph import build_chat_graph
from chat.retrieval import RetrievedChunk, cosine_top_k
from eval.sample_docs import SAMPLE_DOCUMENTS, build_minimal_pdf
from eval.scoring import (
    aggregate_metrics,
    compute_citation_accuracy,
    compute_recall_at_5,
    is_refusal,
    judge_groundedness,
)
from ingestion.chunking import chunk_pages
from ingestion.extract import extract_pages_from_bytes
from shared.db import QuickAnswerDB, utc_now_iso
from shared.llm import LLMClient
from shared.logging import get_logger, log_event
from shared.models import EvalPerQuestionResult, EvalRunResult
from shared.storage import LocalStorage

logger = get_logger("quickanswer.eval")
DATASET_PATH = Path(__file__).parent / "dataset.json"


def load_gold_dataset(path: Path = DATASET_PATH) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _prepare_sample_indices(
    llm_client: LLMClient,
) -> dict[str, tuple[np.ndarray, list[dict[str, Any]]]]:
    """Extract, chunk, and embed the 3 sample documents in memory for reproducible eval."""
    indices: dict[str, tuple[np.ndarray, list[dict[str, Any]]]] = {}
    for name, sample in SAMPLE_DOCUMENTS.items():
        pdf_bytes = build_minimal_pdf(sample.pages)
        pages = extract_pages_from_bytes(pdf_bytes, filename=name)
        chunks = chunk_pages(pages)
        matrix, _ = llm_client.embed_texts([c.text for c in chunks], batch_size=100)
        chunk_dicts = [
            {
                "chunkId": c.chunkId,
                "page": c.page,
                "section": f"Page {c.page}",
                "text": c.text,
                "embeddingIndex": idx,
            }
            for idx, c in enumerate(chunks)
        ]
        indices[name] = (matrix, chunk_dicts)
    return indices


def run_evaluation(
    run_id: Optional[str] = None,
    dataset_version: str = "v1",
    db: Optional[QuickAnswerDB] = None,
    storage: Optional[LocalStorage] = None,
    llm_client: Optional[LLMClient] = None,
    persist: bool = True,
) -> EvalRunResult:
    """Run all 30 gold dataset questions and compute all metrics."""
    run_id = run_id or str(uuid.uuid4())
    llm_client = llm_client or LLMClient()
    dataset = load_gold_dataset()
    created_at = utc_now_iso()

    try:
        doc_indices = _prepare_sample_indices(llm_client)
        results: list[EvalPerQuestionResult] = []
        graph = build_chat_graph(llm_client=llm_client)

        for item in dataset:
            doc_name = item["document"]
            question = item["question"]
            expected_pages = [int(p) for p in item.get("expectedPages", [])]
            q_type = item["type"]

            matrix, chunks = doc_indices[doc_name]
            t0 = time.monotonic()
            q_vec = llm_client.embed_query(question)
            retrieved: list[RetrievedChunk] = cosine_top_k(
                q_vec, matrix, chunks, k=5, query_text=question
            )

            state = graph.invoke(
                {
                    "user_id": "eval-owner",
                    "chat_id": f"eval-{run_id}",
                    "document_id": doc_name,
                    "question": question,
                    "force_route": "DOC_QA",
                    "route": "DOC_QA",
                    "retrieved_chunks": retrieved,
                    "history": [],
                    "summary": "",
                    "retry_count": 0,
                    "token_count": 0,
                    "would_be_cost_usd": 0.0,
                }
            )
            latency_ms = int((time.monotonic() - t0) * 1000)

            answer = state.get("answer", "")
            citations = state.get("citations", [])
            retrieved_pages = [c.page for c in retrieved]
            cited_pages = [int(c.page) for c in citations if c.page is not None]
            chunk_text_map = {c.chunkId: c.text for c in retrieved}
            cited_excerpts = [
                chunk_text_map.get(c.chunkId, c.excerpt) for c in citations if (c.chunkId or c.excerpt)
            ]

            if q_type == "unanswerable":
                refusal_ok = is_refusal(answer)
                results.append(
                    EvalPerQuestionResult(
                        document=doc_name,
                        question=question,
                        type=q_type,
                        expectedPages=[],
                        retrievedPages=retrieved_pages,
                        citedPages=cited_pages,
                        answer=answer,
                        refusalCorrect=refusal_ok,
                        latencyMs=latency_ms,
                        wouldBeCostUsd=float(state.get("would_be_cost_usd", 0.0)),
                        passed=refusal_ok,
                    )
                )
            else:
                recall_hit = compute_recall_at_5(expected_pages, retrieved_pages)
                cit_acc = compute_citation_accuracy(expected_pages, cited_pages)
                grounded = judge_groundedness(
                    question=question,
                    answer=answer,
                    cited_excerpts=cited_excerpts,
                    llm_client=llm_client,
                    answerer_provider="groq",
                )
                passed = recall_hit and cit_acc >= 0.5 and grounded == 1
                results.append(
                    EvalPerQuestionResult(
                        document=doc_name,
                        question=question,
                        type=q_type,
                        expectedPages=expected_pages,
                        retrievedPages=retrieved_pages,
                        citedPages=cited_pages,
                        answer=answer,
                        recallHit=recall_hit,
                        citationAccuracy=cit_acc,
                        groundedness=grounded,
                        latencyMs=latency_ms,
                        wouldBeCostUsd=float(state.get("would_be_cost_usd", 0.0)),
                        passed=passed,
                    )
                )

        metrics = aggregate_metrics(results)
        eval_result = EvalRunResult(
            runId=run_id,
            status="COMPLETED",
            datasetVersion=dataset_version,
            metrics=metrics,
            perQuestion=results,
            createdAt=created_at,
        )
    except Exception as exc:
        logger.exception("Evaluation run failed: %s", exc)
        eval_result = EvalRunResult(
            runId=run_id,
            status="FAILED",
            datasetVersion=dataset_version,
            createdAt=created_at,
            error=str(exc),
        )

    if persist:
        db = db or QuickAnswerDB()
        storage = storage or LocalStorage()
        db.save_eval_run(eval_result)
        storage.put_vector_object(
            key=f"eval/{run_id}.json",
            body=eval_result.model_dump_json(indent=2).encode("utf-8"),
        )
        log_event(logger, "eval_run_saved", runId=run_id, status=eval_result.status)

    return eval_result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run QuickAnswer 2.0 evaluation harness")
    parser.add_argument("--local", action="store_true", help="Print JSON report without persisting")
    args = parser.parse_args()
    res = run_evaluation(persist=not args.local)
    print(res.model_dump_json(indent=2))
