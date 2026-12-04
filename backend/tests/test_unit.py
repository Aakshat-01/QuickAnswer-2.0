"""Unit tests for chunking, cosine retrieval, router parsing, validator, extractors, and scoring."""

from __future__ import annotations

import io
import zipfile
from unittest.mock import MagicMock

import numpy as np
import pytest

from chat.agents import deterministic_route, extract_citation_indices, parse_router_json
from chat.graph import build_chat_graph
from chat.retrieval import clear_retrieval_cache, cosine_top_k
from eval.sample_docs import SAMPLE_DOCUMENTS, build_minimal_pdf
from eval.scoring import (
    aggregate_metrics,
    compute_citation_accuracy,
    compute_recall_at_5,
    is_refusal,
    percentile,
)
from ingestion.chunking import chunk_pages
from ingestion.extract import NoExtractableTextError, PageText, extract_pages_from_bytes
from shared.llm import LLMResult
from shared.models import AgentRoute, EvalPerQuestionResult


def test_chunk_pages_never_crosses_page_boundary():
    pages = [
        PageText(page=1, text=("Alpha sentence. " * 90).strip()),
        PageText(page=2, text=("Beta sentence. " * 90).strip()),
    ]
    chunks = chunk_pages(pages, chunk_size=1000, overlap=150)
    assert len(chunks) >= 4
    p1_chunks = [c for c in chunks if c.page == 1]
    p2_chunks = [c for c in chunks if c.page == 2]
    assert all("Beta" not in c.text for c in p1_chunks)
    assert all("Alpha" not in c.text for c in p2_chunks)
    assert all(len(c.text) <= 1150 for c in chunks)
    # Verify consecutive chunks on page 1 carry overlap from previous segment
    assert len(p1_chunks) >= 2
    assert p1_chunks[0].text[-60:] in p1_chunks[1].text


def test_cosine_top_k_known_ranking_and_floor():
    matrix = np.array(
        [
            [0.6, 0.8, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    chunks = [
        {"chunkId": "c0", "page": 1, "text": "Partial match", "embeddingIndex": 0},
        {"chunkId": "c1", "page": 2, "text": "Unrelated chunk", "embeddingIndex": 1},
        {"chunkId": "c2", "page": 3, "text": "Exact match", "embeddingIndex": 2},
    ]
    query = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    results = cosine_top_k(query, matrix, chunks, k=5, min_score=0.30)
    assert [r.chunkId for r in results] == ["c2", "c0"]
    assert results[0].score == pytest.approx(1.0, abs=1e-4)

    low_query = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    assert cosine_top_k(low_query, matrix, chunks, k=5, min_score=0.30) == []


def test_universal_file_extractors():
    # 1. PDF
    pdf_bytes = build_minimal_pdf(SAMPLE_DOCUMENTS["attention_paper.pdf"].pages)
    pdf_pages = extract_pages_from_bytes(pdf_bytes, "attention_paper.pdf")
    assert len(pdf_pages) == 4
    assert "Transformer" in pdf_pages[0].text

    # 2. Scanned / tiny PDF rejected
    tiny_pdf = build_minimal_pdf(["Too short."])
    with pytest.raises(NoExtractableTextError):
        extract_pages_from_bytes(tiny_pdf, "scan.pdf")

    # 3. DOCX
    docx_buf = io.BytesIO()
    with zipfile.ZipFile(docx_buf, "w") as zf:
        zf.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>Hello from Word document.</w:t></w:r></w:p></w:body></w:document>",
        )
    docx_pages = extract_pages_from_bytes(docx_buf.getvalue(), "notes.docx")
    assert "Hello from Word document." in docx_pages[0].text

    # 4. CSV
    csv_pages = extract_pages_from_bytes(b"name,role\nAlice,Engineer\nBob,Designer", "team.csv")
    assert "name: Alice; role: Engineer" in csv_pages[0].text

    # 5. HTML
    html_pages = extract_pages_from_bytes(
        b"<html><script>bad()</script><body><h1>Title</h1><p>Useful paragraph</p></body></html>",
        "index.html",
    )
    assert "Useful paragraph" in html_pages[0].text
    assert "bad()" not in html_pages[0].text

    # 6. Python source file
    py_pages = extract_pages_from_bytes(b"def greet():\n    return 'hello'\n", "hello.py")
    assert "def greet():" in py_pages[0].text

    # 7. Binary rejected
    with pytest.raises(NoExtractableTextError):
        extract_pages_from_bytes(b"\x00\x01\x02binarydata", "blob.dat")


def test_router_parsing_and_deterministic_overrides():
    assert deterministic_route("Hi there!", "doc-1")[0] == AgentRoute.CHITCHAT.value
    assert deterministic_route("Hello, how are you", None)[0] == AgentRoute.CHITCHAT.value
    assert deterministic_route("Summarize this file", "doc-1")[0] == AgentRoute.REPORT.value
    assert deterministic_route("What is the latest news today?", "doc-1")[0] == AgentRoute.WEB_QA.value
    assert deterministic_route("Explain attention", None)[0] == AgentRoute.WEB_QA.value
    assert deterministic_route("Explain attention", "doc-1")[0] == AgentRoute.REPORT.value
    assert deterministic_route("How many encoder layers does it use?", "doc-1") is None

    route, reason = parse_router_json('```json\n{"route": "DOC_QA", "reason": "ok"}\n```', True)
    assert route == "DOC_QA"
    assert reason == "ok"


def test_extract_citation_indices_and_scoring():
    assert extract_citation_indices("Claim A [2] and Claim B [1] and repeat [2].") == [2, 1]
    assert extract_citation_indices("Skills include Python【3】 and React【1, 2】.") == [3, 1, 2]
    assert is_refusal("I could not find relevant information in the file.")
    assert not is_refusal("The Transformer uses 6 encoder layers [1].")
    assert compute_recall_at_5([2, 4], [1, 3, 2]) is True
    assert compute_citation_accuracy([2], [2, 2, 3]) == pytest.approx(0.6667, abs=1e-4)
    assert percentile([100, 200, 300, 400], 50) == 250.0

    metrics = aggregate_metrics(
        [
            EvalPerQuestionResult(
                document="a.pdf",
                question="q1",
                type="factual",
                recallHit=True,
                citationAccuracy=1.0,
                groundedness=1,
                latencyMs=1000,
                wouldBeCostUsd=0.001,
                passed=True,
            ),
            EvalPerQuestionResult(
                document="a.pdf",
                question="q2",
                type="unanswerable",
                refusalCorrect=True,
                latencyMs=800,
                wouldBeCostUsd=0.0005,
                passed=True,
            ),
        ]
    )
    assert metrics.retrievalRecallAt5 == 1.0
    assert metrics.refusalAccuracy == 1.0
    assert metrics.actualCostInr == 0.0


def test_validator_retries_once_when_citations_missing():
    clear_retrieval_cache()
    mock_llm = MagicMock()
    mock_llm.chat_completion.side_effect = [
        LLMResult(text='{"route": "DOC_QA", "reason": "ok"}', provider="groq", model="m"),
        LLMResult(text="The encoder has 6 layers.", provider="groq", model="m"),
        LLMResult(text="The encoder has 6 layers [1].", provider="groq", model="m"),
    ]
    mock_llm.embed_query.return_value = np.array([1.0, 0.0], dtype=np.float32)

    mock_storage = MagicMock()
    buf = io.BytesIO()
    np.save(buf, np.array([[1.0, 0.0]], dtype=np.float32), allow_pickle=False)
    chunks_json = b'{"chunks": [{"chunkId": "p1_c1", "page": 1, "section": "Page 1", "text": "Encoder has 6 layers.", "embeddingIndex": 0}]}'
    mock_storage.get_vector_object.side_effect = [buf.getvalue(), chunks_json]

    reset_calls = []
    graph = build_chat_graph(
        llm_client=mock_llm,
        storage=mock_storage,
        reset_cb=lambda: reset_calls.append(True),
    )
    state = graph.invoke(
        {
            "user_id": "u1",
            "chat_id": "c1",
            "document_id": "d1",
            "document_version": "v1",
            "question": "How many encoder layers?",
            "history": [],
            "summary": "",
            "retry_count": 0,
            "token_count": 0,
            "would_be_cost_usd": 0.0,
        }
    )
    assert len(reset_calls) == 1
    assert "[1]" in state["answer"]
    assert len(state["citations"]) == 1
    assert state["citations"][0].page == 1


def test_validator_rejects_unsupported_claim_and_triggers_surgical_retry():
    clear_retrieval_cache()
    mock_llm = MagicMock()
    # 1. Router -> DOC_QA
    # 2. Draft answer has an unsupported vendor claim ("NVIDIA") even though it has [1]
    # 3. Validator batched judge returns FAIL on that claim
    # 4. Surgical retry removes "NVIDIA"
    # 5. Validator batched judge returns PASS
    mock_llm.chat_completion.side_effect = [
        LLMResult(text='{"route": "DOC_QA", "reason": "ok"}', provider="groq", model="m"),
        LLMResult(text="Trained on 8 NVIDIA P100 GPUs for 3.5 days [1].", provider="groq", model="m"),
        LLMResult(
            text='{"claims": [{"claim": "8 NVIDIA P100 GPUs", "chunkIndex": 1, "verdict": "FAIL", "reason": "NVIDIA not in chunk"}]}',
            provider="gemini",
            model="m",
        ),
        LLMResult(text="Trained on 8 P100 GPUs for 3.5 days [1].", provider="groq", model="m"),
        LLMResult(
            text='{"claims": [{"claim": "8 P100 GPUs for 3.5 days", "chunkIndex": 1, "verdict": "PASS", "reason": "ok"}]}',
            provider="gemini",
            model="m",
        ),
    ]
    mock_llm.embed_query.return_value = np.array([1.0, 0.0], dtype=np.float32)

    mock_storage = MagicMock()
    buf = io.BytesIO()
    np.save(buf, np.array([[1.0, 0.0]], dtype=np.float32), allow_pickle=False)
    chunks_json = b'{"chunks": [{"chunkId": "p4_c1", "page": 4, "section": "Page 4", "text": "Trained for 3.5 days on 8 P100 GPUs.", "embeddingIndex": 0}]}'
    mock_storage.get_vector_object.side_effect = [buf.getvalue(), chunks_json]

    reset_calls = []
    graph = build_chat_graph(
        llm_client=mock_llm,
        storage=mock_storage,
        reset_cb=lambda: reset_calls.append(True),
    )
    state = graph.invoke(
        {
            "user_id": "u1",
            "chat_id": "c1",
            "document_id": "d1",
            "document_version": "v1",
            "question": "What hardware and duration?",
            "history": [],
            "summary": "",
            "retry_count": 0,
            "token_count": 0,
            "would_be_cost_usd": 0.0,
        }
    )

    assert len(reset_calls) == 1
    assert state["answer"] == "Trained on 8 P100 GPUs for 3.5 days [1]."
    # Confirm surgical retry prompt received both the previous draft and failing claim
    retry_system_msg = mock_llm.chat_completion.call_args_list[3].kwargs["messages"][0]["content"]
    assert "8 NVIDIA P100 GPUs" in retry_system_msg
    assert "Trained on 8 NVIDIA P100 GPUs for 3.5 days [1]." in retry_system_msg


def test_validator_passes_grounded_claims_against_full_chunk():
    clear_retrieval_cache()
    # Supporting text intentionally sits PAST character 280 to prove full chunk text is sent to judge
    long_text = ("Introductory filler sentence. " * 11) + "The system uses VPN access on public Wi-Fi."
    assert len(long_text) > 320

    mock_llm = MagicMock()
    mock_llm.chat_completion.side_effect = [
        LLMResult(text='{"route": "DOC_QA", "reason": "ok"}', provider="groq", model="m"),
        LLMResult(text="Workers must use VPN access on public Wi-Fi [1].", provider="groq", model="m"),
        LLMResult(
            text='{"claims": [{"claim": "VPN access on public Wi-Fi", "chunkIndex": 1, "verdict": "PASS"}]}',
            provider="gemini",
            model="m",
        ),
    ]
    mock_llm.embed_query.return_value = np.array([1.0, 0.0], dtype=np.float32)

    mock_storage = MagicMock()
    buf = io.BytesIO()
    np.save(buf, np.array([[1.0, 0.0]], dtype=np.float32), allow_pickle=False)
    import json
    chunks_json = json.dumps(
        {"chunks": [{"chunkId": "p2_c1", "page": 2, "section": "Page 2", "text": long_text, "embeddingIndex": 0}]}
    ).encode("utf-8")
    mock_storage.get_vector_object.side_effect = [buf.getvalue(), chunks_json]

    reset_calls = []
    graph = build_chat_graph(
        llm_client=mock_llm,
        storage=mock_storage,
        reset_cb=lambda: reset_calls.append(True),
    )
    state = graph.invoke(
        {
            "user_id": "u1",
            "chat_id": "c1",
            "document_id": "d1",
            "document_version": "v1",
            "question": "Is VPN required?",
            "history": [],
            "summary": "",
            "retry_count": 0,
            "token_count": 0,
            "would_be_cost_usd": 0.0,
        }
    )

    assert reset_calls == []
    assert state["answer"] == "Workers must use VPN access on public Wi-Fi [1]."
    judge_prompt = mock_llm.chat_completion.call_args_list[2].kwargs["messages"][0]["content"]
    assert "VPN access on public Wi-Fi" in judge_prompt


def test_validator_returns_honest_fallback_when_retry_still_fails():
    clear_retrieval_cache()
    mock_llm = MagicMock()
    mock_llm.chat_completion.side_effect = [
        LLMResult(text='{"route": "DOC_QA", "reason": "ok"}', provider="groq", model="m"),
        LLMResult(text="Invented budget is $1M [1].", provider="groq", model="m"),
        LLMResult(
            text='{"claims": [{"claim": "$1M", "chunkIndex": 1, "verdict": "FAIL", "reason": "not in chunk"}]}',
            provider="gemini",
            model="m",
        ),
        LLMResult(text="Still invented budget is $2M [1].", provider="groq", model="m"),
        LLMResult(
            text='{"claims": [{"claim": "$2M", "chunkIndex": 1, "verdict": "FAIL", "reason": "not in chunk"}]}',
            provider="gemini",
            model="m",
        ),
    ]
    mock_llm.embed_query.return_value = np.array([1.0, 0.0], dtype=np.float32)

    mock_storage = MagicMock()
    buf = io.BytesIO()
    np.save(buf, np.array([[1.0, 0.0]], dtype=np.float32), allow_pickle=False)
    chunks_json = b'{"chunks": [{"chunkId": "p1_c1", "page": 1, "section": "Page 1", "text": "Only mentions architecture.", "embeddingIndex": 0}]}'
    mock_storage.get_vector_object.side_effect = [buf.getvalue(), chunks_json]

    graph = build_chat_graph(llm_client=mock_llm, storage=mock_storage)
    state = graph.invoke(
        {
            "user_id": "u1",
            "chat_id": "c1",
            "document_id": "d1",
            "document_version": "v1",
            "question": "What was the budget?",
            "history": [],
            "summary": "",
            "retry_count": 0,
            "token_count": 0,
            "would_be_cost_usd": 0.0,
        }
    )

    assert state["answer"] == "I could not find information about that in the uploaded file."
    assert state["citations"] == []


def test_hybrid_retrieval_fixes_warmup_and_reconciliation_misses():
    from ingestion.embed import embed_texts_local

    for doc_name, query, expected_page in [
        ("attention_paper.pdf", "How many warmup steps were used for the learning rate schedule?", 3),
        ("distributed_systems_ch1.pdf", "What conflict reconciliation techniques are used by available systems?", 3),
    ]:
        pages = extract_pages_from_bytes(build_minimal_pdf(SAMPLE_DOCUMENTS[doc_name].pages), doc_name)
        chunks = chunk_pages(pages)
        matrix, _ = embed_texts_local([c.text for c in chunks])
        chunk_dicts = [
            {"chunkId": c.chunkId, "page": c.page, "text": c.text, "embeddingIndex": idx}
            for idx, c in enumerate(chunks)
        ]
        q_vec, _ = embed_texts_local([query])
        hits = cosine_top_k(q_vec[0], matrix, chunk_dicts, k=5, query_text=query)
        assert hits, f"Expected retrieval hit for {query}"
        assert expected_page in [h.page for h in hits]


def _make_mock_two_doc_storage():
    """Build LocalStorage mock with two multi-chunk documents for multi-file tests."""
    import json

    doc_a_vec = np.array(
        [
            [0.98, 0.0],
            [0.95, 0.0],
            [0.92, 0.0],
            [0.90, 0.0],
            [0.88, 0.0],
            [0.86, 0.0],
        ],
        dtype=np.float32,
    )
    doc_b_vec = np.array(
        [
            [0.55, 0.835],
            [0.52, 0.854],
            [0.50, 0.866],
            [0.48, 0.877],
        ],
        dtype=np.float32,
    )
    doc_a_chunks = [
        {"chunkId": f"a_c{i}", "page": i + 1, "section": f"Page {i + 1}", "text": f"UC1 Healthcare triage detail {i}.", "embeddingIndex": i}
        for i in range(6)
    ]
    doc_b_chunks = [
        {"chunkId": f"b_c{i}", "page": i + 1, "section": f"Page {i + 1}", "text": f"UC2 Supply chain routing detail {i}.", "embeddingIndex": i}
        for i in range(4)
    ]

    def save_npy(arr):
        buf = io.BytesIO()
        np.save(buf, arr, allow_pickle=False)
        return buf.getvalue()

    objects = {
        "u1/doc-a/embeddings.npy": save_npy(doc_a_vec),
        "u1/doc-a/chunks.json": json.dumps({"filename": "UC1.pdf", "chunks": doc_a_chunks}).encode("utf-8"),
        "u1/doc-b/embeddings.npy": save_npy(doc_b_vec),
        "u1/doc-b/chunks.json": json.dumps({"filename": "UC2.pdf", "chunks": doc_b_chunks}).encode("utf-8"),
    }
    mock_storage = MagicMock()
    mock_storage.get_vector_object.side_effect = lambda key: objects[key]
    return mock_storage


def test_multi_doc_explain_routes_to_report_with_both_files_and_citations():
    clear_retrieval_cache()
    mock_storage = _make_mock_two_doc_storage()
    mock_llm = MagicMock()
    mock_llm.chat_completion.side_effect = [
        LLMResult(text="UC1 covers healthcare triage (UC1.pdf · p. 1).", provider="groq", model="m"),
        LLMResult(text="UC2 covers supply chain routing (UC2.pdf · p. 1).", provider="groq", model="m"),
        LLMResult(
            text="## UC1.pdf\nHealthcare triage workflow (p. 1) [1].\n\n## UC2.pdf\nSupply chain routing workflow (p. 1) [2].",
            provider="groq",
            model="m",
        ),
    ]

    graph = build_chat_graph(llm_client=mock_llm, storage=mock_storage)
    state = graph.invoke(
        {
            "user_id": "u1",
            "chat_id": "c1",
            "document_id": "doc-a",
            "document_ids": ["doc-a", "doc-b"],
            "document_versions": {"doc-a": "v1", "doc-b": "v1"},
            "document_filenames": {"doc-a": "UC1.pdf", "doc-b": "UC2.pdf"},
            "question": "Explain both documents",
            "history": [],
            "summary": "",
            "retry_count": 0,
            "token_count": 0,
            "would_be_cost_usd": 0.0,
        }
    )

    assert state["route"] == AgentRoute.REPORT.value
    assert "UC1.pdf" in state["answer"] and "UC2.pdf" in state["answer"]
    assert "Healthcare triage" in state["answer"] and "Supply chain routing" in state["answer"]
    cited_docs = {c.documentId for c in state["citations"]}
    assert cited_docs == {"doc-a", "doc-b"}


def test_per_document_retrieval_allocation_guarantees_second_file_representation():
    from chat.retrieval import search_documents

    clear_retrieval_cache()
    mock_storage = _make_mock_two_doc_storage()
    mock_llm = MagicMock()
    mock_llm.embed_query.return_value = np.array([1.0, 0.0], dtype=np.float32)

    hits = search_documents(
        question="specific triage routing details",
        document_ids=["doc-a", "doc-b"],
        versions={"doc-a": "v1", "doc-b": "v1"},
        filenames={"doc-a": "UC1.pdf", "doc-b": "UC2.pdf"},
        user_id="u1",
        storage=mock_storage,
        llm_client=mock_llm,
    )

    assert len(hits) == 10  # 5 * 2 docs, capped at 12
    doc_b_hits = [h for h in hits if h.documentId == "doc-b"]
    doc_a_hits = [h for h in hits if h.documentId == "doc-a"]
    assert len(doc_b_hits) >= 3
    assert len(doc_a_hits) >= 3


def test_meta_question_returns_deterministic_attached_files_reply():
    clear_retrieval_cache()
    mock_llm = MagicMock()
    graph = build_chat_graph(llm_client=mock_llm)

    for q in [
        "can you give me answers from 2 different pdfs",
        "what files do I have?",
    ]:
        state = graph.invoke(
            {
                "user_id": "u1",
                "chat_id": "c1",
                "document_id": "doc-a",
                "document_ids": ["doc-a", "doc-b"],
                "document_filenames": {"doc-a": "UC1_problem.pdf", "doc-b": "UC2_problem.pdf"},
                "question": q,
                "history": [],
                "summary": "",
                "retry_count": 0,
                "token_count": 0,
                "would_be_cost_usd": 0.0,
            }
        )
        assert "UC1_problem.pdf" in state["answer"]
        assert "UC2_problem.pdf" in state["answer"]
        assert state["citations"] == []

    mock_llm.chat_completion.assert_not_called()


def test_broad_doc_qa_fallback_and_unanswerable_specific_refusal_guard():
    import json

    clear_retrieval_cache()
    # 5 + 5 = 10 chunks (> 8) so specific unanswerable question must NOT trigger small-doc fallback.
    # Orthogonal query vector yields ~0.20 cosine (under 0.30 floor, above 0.15 fallback).
    vec = np.array([[0.20, 0.9798]] * 5, dtype=np.float32)

    def save_npy(arr):
        buf = io.BytesIO()
        np.save(buf, arr, allow_pickle=False)
        return buf.getvalue()

    objects = {
        "u1/doc-a/embeddings.npy": save_npy(vec),
        "u1/doc-a/chunks.json": json.dumps(
            {
                "filename": "UC1.pdf",
                "chunks": [
                    {"chunkId": f"a{i}", "page": i + 1, "section": f"Page {i + 1}", "text": f"UC1 builds an AI triage assistant detail {i}.", "embeddingIndex": i}
                    for i in range(5)
                ],
            }
        ).encode("utf-8"),
        "u1/doc-b/embeddings.npy": save_npy(vec),
        "u1/doc-b/chunks.json": json.dumps(
            {
                "filename": "UC2.pdf",
                "chunks": [
                    {"chunkId": f"b{i}", "page": i + 1, "section": f"Page {i + 1}", "text": f"UC2 automates warehouse forecasting detail {i}.", "embeddingIndex": i}
                    for i in range(5)
                ],
            }
        ).encode("utf-8"),
    }
    mock_storage = MagicMock()
    mock_storage.get_vector_object.side_effect = lambda key: objects[key]

    mock_llm = MagicMock()
    mock_llm.embed_query.return_value = np.array([1.0, 0.0], dtype=np.float32)

    # 1. Specific unanswerable factual question MUST NOT use fallback -> honest refusal
    graph = build_chat_graph(llm_client=mock_llm, storage=mock_storage)
    refusal_state = graph.invoke(
        {
            "user_id": "u1",
            "chat_id": "c1",
            "document_id": "doc-a",
            "document_ids": ["doc-a", "doc-b"],
            "document_versions": {"doc-a": "v1", "doc-b": "v1"},
            "document_filenames": {"doc-a": "UC1.pdf", "doc-b": "UC2.pdf"},
            "force_route": "DOC_QA",
            "route": "DOC_QA",
            "question": "What was the exact financial training budget in US dollars?",
            "history": [],
            "summary": "",
            "retry_count": 0,
            "token_count": 0,
            "would_be_cost_usd": 0.0,
        }
    )
    assert refusal_state["retrieval_empty"] is True
    assert refusal_state["retrieval_path"] == "empty"
    assert "could not find" in refusal_state["answer"].lower()
    assert refusal_state["citations"] == []

    # 2. Broad question forced into DOC_QA triggers Fix 3 fallback across both files
    mock_llm.chat_completion.side_effect = [
        LLMResult(
            text="UC1 builds an AI triage assistant [1], and UC2 automates warehouse forecasting [4].",
            provider="groq",
            model="m",
        ),
        LLMResult(
            text='{"claims": [{"claim": "UC1 builds an AI triage assistant", "chunkIndex": 1, "verdict": "PASS"}, {"claim": "UC2 automates warehouse forecasting", "chunkIndex": 4, "verdict": "PASS"}]}',
            provider="gemini",
            model="m",
        ),
    ]
    broad_state = graph.invoke(
        {
            "user_id": "u1",
            "chat_id": "c1",
            "document_id": "doc-a",
            "document_ids": ["doc-a", "doc-b"],
            "document_versions": {"doc-a": "v1", "doc-b": "v1"},
            "document_filenames": {"doc-a": "UC1.pdf", "doc-b": "UC2.pdf"},
            "force_route": "DOC_QA",
            "route": "DOC_QA",
            "question": "Explain both documents",
            "history": [],
            "summary": "",
            "retry_count": 0,
            "token_count": 0,
            "would_be_cost_usd": 0.0,
        }
    )
    assert broad_state["retrieval_path"] == "fallback"
    assert broad_state["retrieval_empty"] is False
    assert {c.documentId for c in broad_state["citations"]} == {"doc-a", "doc-b"}


def test_stale_dimension_matrix_auto_reembeds_and_logs_warning(tmp_path):
    import json
    from unittest.mock import patch
    from chat import retrieval as retrieval_mod
    from shared.errors import ValidationError
    from shared.llm import LLMClient
    from shared.storage import LocalStorage

    clear_retrieval_cache()
    storage = LocalStorage(tmp_path / "data")
    rng = np.random.default_rng(42)
    stale_matrix = rng.standard_normal((3, 3072)).astype(np.float32)
    buf = io.BytesIO()
    np.save(buf, stale_matrix, allow_pickle=False)

    chunks_payload = {
        "documentId": "doc-stale",
        "filename": "resume_old.pdf",
        "version": "v1",
        "embeddingModel": "gemini-embedding-001",
        "dimension": 3072,
        "chunks": [
            {"chunkId": "p1_c0", "page": 1, "section": "Page 1", "text": "Aakshat Gupta — Software Engineer.", "embeddingIndex": 0},
            {"chunkId": "p1_c1", "page": 1, "section": "Page 1", "text": "Education: IIIT Delhi, B.Tech CSE, CGPA 9.1.", "embeddingIndex": 1},
            {"chunkId": "p1_c2", "page": 1, "section": "Page 1", "text": "Experience: Built FastAPI and LangGraph systems.", "embeddingIndex": 2},
        ],
    }
    storage.put_vector_object("u1/doc-stale/embeddings.npy", buf.getvalue())
    storage.put_vector_object("u1/doc-stale/chunks.json", json.dumps(chunks_payload).encode("utf-8"))

    client = LLMClient()
    with patch.object(retrieval_mod.logger, "warning", wraps=retrieval_mod.logger.warning) as warn_spy:
        hits = retrieval_mod.search_documents(
            question="What is the CGPA and university?",
            document_ids=["doc-stale"],
            versions={"doc-stale": "v1"},
            filenames={"doc-stale": "resume_old.pdf"},
            user_id="u1",
            storage=storage,
            llm_client=client,
        )

    assert any(
        ("Re-embedded document %s: stored dim %s != current %s", "doc-stale", 3072, 384) == call.args
        or ("Re-embedded document doc-stale: stored dim 3072 != current 384" in (call.args[0] % call.args[1:] if len(call.args) > 1 else str(call.args[0])))
        for call in warn_spy.call_args_list
    )
    assert hits and any("9.1" in h.text for h in hits)

    healed_matrix = np.load(io.BytesIO(storage.get_vector_object("u1/doc-stale/embeddings.npy")), allow_pickle=False)
    assert healed_matrix.shape == (3, 384)
    healed_meta = json.loads(storage.get_vector_object("u1/doc-stale/chunks.json").decode("utf-8"))
    assert healed_meta["dimension"] == 384
    assert healed_meta["embeddingModel"] == "all-MiniLM-L6-v2"

    # Re-embed failure surfaces clear re-upload error instead of silent empty retrieval
    clear_retrieval_cache()
    storage.put_vector_object("u1/doc-broken/embeddings.npy", buf.getvalue())
    storage.put_vector_object("u1/doc-broken/chunks.json", json.dumps(chunks_payload).encode("utf-8"))
    broken_llm = MagicMock()
    broken_llm.embed_query.return_value = np.ones((384,), dtype=np.float32)
    broken_llm.embed_texts.side_effect = RuntimeError("model load error")
    with pytest.raises(ValidationError, match="needs re-uploading"):
        retrieval_mod.search_documents(
            question="What is the CGPA?",
            document_ids=["doc-broken"],
            user_id="u1",
            storage=storage,
            llm_client=broken_llm,
        )


def test_small_resume_identity_and_factual_questions_with_real_embeddings(tmp_path):
    import json
    from ingestion.embed import embed_texts_local
    from shared.storage import LocalStorage

    clear_retrieval_cache()
    storage = LocalStorage(tmp_path / "data")
    resume_chunks = [
        {"chunkId": "r0", "page": 1, "section": "Page 1", "text": "Aakshat Gupta — Software Engineer | GitHub: Avh09", "embeddingIndex": 0},
        {"chunkId": "r1", "page": 1, "section": "Page 1", "text": "Education: Netaji Subhas University of Technology (NSUT), CGPA: 8.94.", "embeddingIndex": 1},
        {"chunkId": "r2", "page": 1, "section": "Page 1", "text": "Experience: Built RAG backend services in Python and FastAPI.", "embeddingIndex": 2},
        {"chunkId": "r3", "page": 1, "section": "Page 1", "text": "Projects: QuickAnswer 2.0 full-stack document assistant.", "embeddingIndex": 3},
    ]
    mat, model_name = embed_texts_local([c["text"] for c in resume_chunks])
    buf = io.BytesIO()
    np.save(buf, mat, allow_pickle=False)
    storage.put_vector_object("u1/doc-res/embeddings.npy", buf.getvalue())
    storage.put_vector_object(
        "u1/doc-res/chunks.json",
        json.dumps(
            {
                "documentId": "doc-res",
                "filename": "Aakshat_Gupta_Software.pdf",
                "embeddingModel": model_name,
                "dimension": 384,
                "chunks": resume_chunks,
            }
        ).encode("utf-8"),
    )

    mock_llm = MagicMock()
    mock_llm.embed_query.side_effect = lambda q: embed_texts_local([q])[0][0]

    for question, reply, claim in [
        ("What is his name", "His name is Aakshat Gupta [1].", "Aakshat Gupta"),
        ("What is the college", "The college is Netaji Subhas University of Technology (NSUT) [1].", "NSUT"),
        ("What is the CGPA", "The CGPA is 8.94 [1].", "8.94"),
        ("Whose resume is this", "This is the resume of Aakshat Gupta [1].", "Aakshat Gupta"),
    ]:
        mock_llm.chat_completion.side_effect = [
            LLMResult(text=reply, provider="groq", model="m"),
            LLMResult(text=json.dumps({"claims": [{"claim": claim, "chunkIndex": 1, "verdict": "PASS"}]}), provider="gemini", model="m"),
        ]
        graph = build_chat_graph(llm_client=mock_llm, storage=storage)
        state = graph.invoke(
            {
                "user_id": "u1",
                "chat_id": "c1",
                "document_id": "doc-res",
                "document_ids": ["doc-res"],
                "document_versions": {"doc-res": "v1"},
                "document_filenames": {"doc-res": "Aakshat_Gupta_Software.pdf"},
                "question": question,
                "history": [],
                "summary": "",
                "retry_count": 0,
                "token_count": 0,
                "would_be_cost_usd": 0.0,
            }
        )
        assert state["route"] == AgentRoute.DOC_QA.value
        assert state["retrieval_empty"] is False
        assert len(state["citations"]) >= 1
        assert state["answer"] == reply


def test_identity_question_routes_to_doc_qa_and_web_fallback_never_mentions_file():
    from chat.agents import validator_node

    assert deterministic_route("What is his name", "doc-1")[0] == AgentRoute.DOC_QA.value
    assert deterministic_route("Whose resume is this", "doc-1")[0] == AgentRoute.DOC_QA.value

    reset_calls = []
    out = validator_node(
        {
            "route": AgentRoute.WEB_QA.value,
            "answer": "Uncited web claim without sources",
            "citations": [],
            "retrieval_empty": False,
            "retry_count": 1,
        },
        reset_cb=lambda: reset_calls.append(True),
    )
    assert "uploaded file" not in out["answer"].lower()
    assert "web results" in out["answer"].lower()
