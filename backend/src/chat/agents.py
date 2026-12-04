"""Router, DocAgent, WebAgent, ReportAgent, DirectReply, and Validator node logic."""

from __future__ import annotations

import json
import os
import re
from typing import Callable, Optional, TypedDict

from chat.prompts import (
    CHITCHAT_PROMPT,
    DOC_QA_PROMPT,
    DOC_QA_STRICT_PROMPT,
    REPORT_MAP_PROMPT,
    REPORT_MULTI_REDUCE_PROMPT,
    REPORT_REDUCE_PROMPT,
    REWRITE_PROMPT,
    ROUTER_PROMPT,
    SUMMARY_PROMPT,
    WEB_QA_PROMPT,
)
from chat.retrieval import (
    RetrievedChunk,
    count_total_chunks,
    fallback_broad_chunks,
    get_leading_chunks,
    load_document_vectors,
    search_documents,
)
from shared.llm import LLMClient, StreamCallback
from shared.logging import get_logger, log_event
from shared.models import AgentRoute, Citation
from shared.storage import LocalStorage

logger = get_logger("quickanswer.chat.agents")

_GREETING_PATTERN = re.compile(
    r"^\s*(hi|hello|hey|hi there|hello there|hey there|good morning|good afternoon|good evening|"
    r"how are you|how's it going|what's up|thanks|thank you|bye|ok|okay)"
    r"([,\s]+(how are you|how's it going|there))?[!.\?\s]*$",
    re.IGNORECASE,
)
_REPORT_KEYWORDS = (
    "summarise",
    "summarize",
    "summary",
    "report",
    "overview",
    "explain",
    "describe",
    "walk me through",
    "problem statement",
    "what is this document",
    "what are these documents",
    "both files",
    "all files",
    "each file",
    "compare",
)
_BROAD_DOC_PHRASES = (
    "about this document",
    "about the document",
    "about this file",
    "about the file",
    "about these files",
    "about these documents",
    "what is this file",
    "what is this pdf",
    "what are these pdfs",
    "what are these files",
    "tell me about the doc",
    "tell me about the file",
    "tell me about this",
    "tell me about both",
)
_META_CAPABILITY_RE = re.compile(
    r"\b(?:can you|could you|are you able to|do you|did you|will you)\b"
    r".*\b(?:pdf|pdfs|file|files|document|documents|both|answer from|different pdfs|multiple)\b",
    re.IGNORECASE,
)
_META_INVENTORY_RE = re.compile(
    r"(?:^\s*(?:what|which|how many|list|show)\b.*\b(?:files?|documents?|pdfs?)\b"
    r".*\b(?:attached|uploaded|selected|loaded|do i have|have i|are here|are there|do you see)\b"
    r"|^\s*what\s+(?:files|documents|pdfs)\s+(?:do i have|are attached|are uploaded)\s*\??\s*$)",
    re.IGNORECASE,
)
_IDENTITY_SUBJECT_RE = re.compile(
    r"\b(?:whose\s+(?:resume|cv|file|document|pdf|profile)"
    r"|who\s+is\s+(?:this|he|she|the\s+(?:candidate|applicant|author|person))"
    r"|what(?:'s|\s+is)\s+(?:his|her|their|the)\s+(?:name|cgpa|gpa|college|university|school|degree|email|phone)"
    r"|which\s+(?:college|university|school|company)"
    r"|what\s+(?:college|university|school)\b"
    r"|cgpa\b"
    r"|candidate\s+name\b"
    r"|who\s+wrote\s+this)\b",
    re.IGNORECASE,
)
_EXTERNAL_WEB_KEYWORDS = (
    "latest news",
    "today",
    "current price",
    "weather",
    "search the web",
    "search online",
    "live web",
    "google",
    "stock price",
)
_REFUSAL_MARKERS = (
    "does not contain",
    "doesn't contain",
    "does not cover",
    "doesn't cover",
    "could not find",
    "couldn't find",
    "not mentioned",
    "no information",
    "not enough information",
    "not provided in",
    "cannot answer",
    "can't answer",
)


class ChatGraphState(TypedDict, total=False):
    user_id: str
    chat_id: str
    document_id: Optional[str]
    document_ids: list[str]
    document_version: str
    document_versions: dict[str, str]
    document_filenames: dict[str, str]
    question: str
    standalone_question: str
    history: list[dict[str, str]]
    summary: str
    force_route: Optional[str]
    route: str
    route_reason: str
    direct_answer: Optional[str]
    retrieval_path: Optional[str]
    retrieved_chunks: list[RetrievedChunk]
    web_results: list[dict[str, str]]
    retrieval_empty: bool
    answer: str
    previous_answer: str
    failing_claims: list[str]
    citations: list[Citation]
    retry_count: int
    needs_retry: bool
    token_count: int
    would_be_cost_usd: float


def extract_citation_indices(text: str) -> list[int]:
    """Return unique 1-based citation indices from `[1]`, `[1, 2]`, or `【1】` markers."""
    seen: set[int] = set()
    ordered: list[int] = []
    for match in re.finditer(r"(?:\[|【)\s*(\d+(?:\s*,\s*\d+)*)(?:†[^】]*)?\s*(?:\]|】)", text):
        for part in match.group(1).split(","):
            idx = int(part.strip())
            if idx not in seen:
                seen.add(idx)
                ordered.append(idx)
    return ordered


def _normalize_citation_brackets(text: str) -> str:
    """Normalize Unicode lenticular citation markers like `【3】` into `[3]`."""
    return re.sub(
        r"【\s*(\d+(?:\s*,\s*\d+)*)(?:†[^】]*)?\s*】",
        lambda m: "[" + m.group(1).replace(" ", "") + "]",
        text,
    )


def parse_router_json(raw_text: str, has_document: bool) -> tuple[str, str]:
    """Parse strict JSON router output with safe deterministic fallback."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        data = json.loads(cleaned)
        route = str(data.get("route", "")).upper().strip()
        reason = str(data.get("reason", ""))
        valid_routes = {r.value for r in AgentRoute}
        if route in valid_routes:
            if not has_document and route in (AgentRoute.DOC_QA.value, AgentRoute.REPORT.value):
                return AgentRoute.WEB_QA.value, "No file selected; routed to web/general mode."
            return route, reason
    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    fallback = AgentRoute.DOC_QA.value if has_document else AgentRoute.WEB_QA.value
    return fallback, "Router fallback"


def _is_identity_subject_question(question: str) -> bool:
    return bool(_IDENTITY_SUBJECT_RE.search(question.strip()))


def _has_broad_doc_intent(question: str) -> bool:
    q_lower = question.lower().strip()
    return any(kw in q_lower for kw in _REPORT_KEYWORDS) or any(
        phrase in q_lower for phrase in _BROAD_DOC_PHRASES
    )


def is_meta_file_question(question: str) -> bool:
    """Return True when the user asks about the attached files or multi-file capability."""
    q_lower = question.lower().strip()
    if _META_INVENTORY_RE.search(q_lower):
        return True
    if _META_CAPABILITY_RE.search(q_lower) and not _has_broad_doc_intent(q_lower):
        # Avoid intercepting explicit factual queries like "Can you find the salary in this PDF?"
        if any(
            marker in q_lower
            for marker in ("say about", "says about", "mention", "state about", "find the", "what is the")
        ):
            return False
        return True
    return False


def build_meta_file_reply(doc_ids: list[str], filenames: dict[str, str]) -> str:
    """Build deterministic confirmation listing all attached filenames."""
    names = [filenames.get(did) or did for did in doc_ids]
    if len(names) == 1:
        return f"Yes — I can answer questions from the attached file: {names[0]}. Ask me anything about it."
    if len(names) == 2:
        return (
            f"Yes — I can answer from both attached files: {names[0]} and {names[1]}. "
            "Ask me about either, or both together."
        )
    listed = ", ".join(names[:-1]) + f", and {names[-1]}"
    return (
        f"Yes — I can answer from all {len(names)} attached files: {listed}. "
        "Ask me about any of them, or all together."
    )


def deterministic_route(
    question: str,
    document_id: Optional[str],
    document_ids: Optional[list[str]] = None,
) -> Optional[tuple[str, str]]:
    """Apply fast deterministic routing rules before calling the LLM router."""
    q_lower = question.lower().strip()
    effective_docs = [
        d
        for d in (
            document_ids
            if document_ids is not None
            else ([document_id] if document_id and document_id != "WEB" else [])
        )
        if d and d != "WEB"
    ]
    has_doc = bool(effective_docs)

    if _GREETING_PATTERN.match(q_lower):
        return AgentRoute.CHITCHAT.value, "Greeting or conversational pleasantry"

    if not has_doc:
        return AgentRoute.WEB_QA.value, "No file selected — web/general mode"

    if is_meta_file_question(question):
        return AgentRoute.CHITCHAT.value, "Meta question about attached files"

    if any(kw in q_lower for kw in _REPORT_KEYWORDS):
        return AgentRoute.REPORT.value, "Summary/report/whole-document keyword override"

    if any(kw in q_lower for kw in _EXTERNAL_WEB_KEYWORDS):
        return AgentRoute.WEB_QA.value, "Explicit current/external web keyword override"

    if _is_identity_subject_question(question):
        return AgentRoute.DOC_QA.value, "Document subject/identity query"

    return None


def rewrite_node(state: ChatGraphState, llm_client: LLMClient) -> ChatGraphState:
    """Rewrite follow-up question into a standalone query when conversation history exists."""
    question = state["question"]
    if _GREETING_PATTERN.match(question.lower().strip()):
        return {"standalone_question": question}

    history = state.get("history") or []
    summary = state.get("summary") or ""
    if not history and not summary:
        return {"standalone_question": question}

    formatted_history = "\n".join(
        f"{m['role'].upper()}: {m['text']}" for m in history[-6:]
    )
    prompt = REWRITE_PROMPT.format(
        summary=summary or "None",
        history=formatted_history or "None",
        question=question,
    )
    result = llm_client.chat_completion(
        messages=[{"role": "user", "content": prompt}],
        fast=True,
        temperature=0.0,
        max_tokens=180,
    )
    rewritten = result.text.strip() or question
    return {
        "standalone_question": rewritten,
        "token_count": state.get("token_count", 0) + result.total_tokens,
        "would_be_cost_usd": state.get("would_be_cost_usd", 0.0) + result.would_be_cost_usd,
    }


def _state_doc_ids(state: ChatGraphState) -> list[str]:
    doc_ids = [d for d in (state.get("document_ids") or []) if d and d != "WEB"]
    if not doc_ids:
        single = state.get("document_id")
        if single and single != "WEB":
            doc_ids = [single]
    return doc_ids


def router_node(state: ChatGraphState, llm_client: LLMClient) -> ChatGraphState:
    """Classify the query into DOC_QA, WEB_QA, REPORT, or CHITCHAT."""
    if state.get("force_route"):
        return {"route": state["force_route"], "route_reason": "Forced route"}

    question = state.get("standalone_question") or state["question"]
    doc_ids = _state_doc_ids(state)
    primary_doc = doc_ids[0] if doc_ids else None
    has_doc = bool(doc_ids)

    override = deterministic_route(question, primary_doc, document_ids=doc_ids)
    if override:
        out: ChatGraphState = {"route": override[0], "route_reason": override[1]}
        if override[1] == "Meta question about attached files":
            out["direct_answer"] = build_meta_file_reply(
                doc_ids, dict(state.get("document_filenames") or {})
            )
        return out

    system_msg = ROUTER_PROMPT.format(has_document="yes" if has_doc else "no")
    result = llm_client.chat_completion(
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": question},
        ],
        fast=True,
        temperature=0.0,
        max_tokens=120,
        response_format_json=True,
    )
    route, reason = parse_router_json(result.text, has_document=has_doc)
    return {
        "route": route,
        "route_reason": reason,
        "token_count": state.get("token_count", 0) + result.total_tokens,
        "would_be_cost_usd": state.get("would_be_cost_usd", 0.0) + result.would_be_cost_usd,
    }


def doc_agent_node(
    state: ChatGraphState,
    llm_client: LLMClient,
    storage: Optional[LocalStorage] = None,
    stream_cb: Optional[StreamCallback] = None,
) -> ChatGraphState:
    """Retrieve relevant chunks across attached files and generate a cited answer."""
    question = state.get("standalone_question") or state["question"]
    doc_ids = _state_doc_ids(state)
    user_id = state.get("user_id") or ""
    versions = dict(state.get("document_versions") or {})
    if state.get("document_id") and state.get("document_version"):
        versions.setdefault(state["document_id"], state["document_version"])
    filenames = dict(state.get("document_filenames") or {})
    retry_count = state.get("retry_count", 0)

    chunks = state.get("retrieved_chunks")
    retrieval_path = "normal"
    if chunks is None:
        chunks = search_documents(
            question=question,
            document_ids=doc_ids,
            versions=versions,
            filenames=filenames,
            user_id=user_id,
            storage=storage,
            llm_client=llm_client,
        )
        if not chunks and doc_ids:
            total_chunks = count_total_chunks(
                doc_ids,
                versions=versions,
                user_id=user_id,
                storage=storage,
            )
            is_identity = _is_identity_subject_question(question)
            is_broad = _has_broad_doc_intent(question)

            if total_chunks <= 8:
                relaxed = search_documents(
                    question=question,
                    document_ids=doc_ids,
                    versions=versions,
                    filenames=filenames,
                    k=3,
                    user_id=user_id,
                    min_score=0.15,
                    storage=storage,
                    llm_client=llm_client,
                )
                merged: list[RetrievedChunk] = []
                seen_keys: set[tuple[str, str]] = set()
                if is_identity or is_broad:
                    leading = get_leading_chunks(
                        doc_ids,
                        per_doc=1,
                        question=question,
                        versions=versions,
                        filenames=filenames,
                        user_id=user_id,
                        storage=storage,
                        llm_client=llm_client,
                    )
                    for item in leading:
                        key = (item.documentId, item.chunkId)
                        if key not in seen_keys:
                            seen_keys.add(key)
                            merged.append(item)
                for item in relaxed:
                    key = (item.documentId, item.chunkId)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        merged.append(item)
                chunks = merged[: max(3, len(doc_ids) + 2)]
                if chunks:
                    retrieval_path = "small_doc_fallback"
            elif is_broad:
                chunks = fallback_broad_chunks(
                    question=question,
                    document_ids=doc_ids,
                    versions=versions,
                    filenames=filenames,
                    user_id=user_id,
                    relaxed_floor=0.15,
                    storage=storage,
                    llm_client=llm_client,
                )
                if chunks:
                    retrieval_path = "fallback"

    if not chunks:
        log_event(
            logger,
            "doc_agent_retrieval",
            retrievalPath="empty",
            docCount=len(doc_ids),
        )
        refusal = (
            "I could not find relevant information in the attached file(s) to answer that question."
        )
        if stream_cb:
            stream_cb(refusal)
        return {
            "retrieved_chunks": [],
            "retrieval_empty": True,
            "retrieval_path": "empty",
            "answer": refusal,
            "citations": [],
            "needs_retry": False,
        }

    log_event(
        logger,
        "doc_agent_retrieval",
        retrievalPath=retrieval_path,
        chunkCount=len(chunks),
        docCount=len(doc_ids),
    )

    excerpts = "\n\n".join(
        f"[{i}] ({(c.filename + ' · ') if c.filename else ''}{c.section or f'Page {c.page}'}, chunk {c.chunkId}): {c.text}"
        for i, c in enumerate(chunks, start=1)
    )
    if retry_count > 0:
        failing_list = state.get("failing_claims") or ["Missing inline [n] citations."]
        failing_text = "\n".join(f"- {claim}" for claim in failing_list)
        system_prompt = DOC_QA_STRICT_PROMPT.format(
            previous_answer=state.get("previous_answer") or state.get("answer") or "(empty)",
            failing_claims=failing_text,
            excerpts=excerpts,
        )
    else:
        system_prompt = DOC_QA_PROMPT.format(
            context_summary=state.get("summary") or "None",
            excerpts=excerpts,
        )
    messages = [{"role": "system", "content": system_prompt}]
    for m in (state.get("history") or [])[-6:]:
        messages.append({"role": m["role"], "content": m["text"]})
    messages.append({"role": "user", "content": state["question"]})

    result = llm_client.chat_completion(
        messages=messages,
        fast=False,
        temperature=0.1 if retry_count > 0 else 0.2,
        max_tokens=1100,
        stream_cb=stream_cb,
    )

    normalized_answer = _normalize_citation_brackets(result.text)
    indices = extract_citation_indices(normalized_answer)
    citations: list[Citation] = []
    for idx in indices:
        if 1 <= idx <= len(chunks):
            c = chunks[idx - 1]
            citations.append(
                Citation(
                    index=idx,
                    filename=c.filename or filenames.get(c.documentId, "") or None,
                    documentId=c.documentId or None,
                    page=c.page,
                    section=c.section or f"Page {c.page}",
                    chunkId=c.chunkId,
                    excerpt=c.text[:280],
                    score=c.score,
                )
            )

    return {
        "retrieved_chunks": chunks,
        "retrieval_empty": False,
        "retrieval_path": retrieval_path,
        "answer": normalized_answer,
        "citations": citations,
        "token_count": state.get("token_count", 0) + result.total_tokens,
        "would_be_cost_usd": state.get("would_be_cost_usd", 0.0) + result.would_be_cost_usd,
    }


def web_agent_node(
    state: ChatGraphState,
    llm_client: LLMClient,
    stream_cb: Optional[StreamCallback] = None,
) -> ChatGraphState:
    """Run Google Serper web search (or fallback general LLM reply if Serper key unset)."""
    question = state.get("standalone_question") or state["question"]
    results = state.get("web_results")
    if results is None:
        try:
            results = llm_client.web_search(question, num=5)
        except Exception:
            results = []

    if not results:
        # Allow general conversational assistant reply when Serper is unavailable/empty
        messages = [
            {
                "role": "system",
                "content": (
                    "You are QuickAnswer, a helpful general and web AI assistant. "
                    "Answer clearly and accurately without referencing any uploaded files. "
                    "If live web search returned no results and you cannot verify current facts, "
                    "let the user know web search returned no results."
                ),
            }
        ]
        for m in (state.get("history") or [])[-6:]:
            messages.append({"role": m["role"], "content": m["text"]})
        messages.append({"role": "user", "content": state["question"]})
        result = llm_client.chat_completion(
            messages=messages,
            fast=False,
            temperature=0.3,
            max_tokens=1100,
            stream_cb=stream_cb,
        )
        return {
            "web_results": [],
            "retrieval_empty": True,
            "answer": result.text,
            "citations": [],
            "token_count": state.get("token_count", 0) + result.total_tokens,
            "would_be_cost_usd": state.get("would_be_cost_usd", 0.0) + result.would_be_cost_usd,
        }

    formatted = "\n\n".join(
        f"[{i}] {r['title']} ({r['url']}): {r['snippet']}"
        for i, r in enumerate(results, start=1)
    )
    system_prompt = WEB_QA_PROMPT.format(results=formatted)
    result = llm_client.chat_completion(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": state["question"]},
        ],
        fast=False,
        temperature=0.2,
        max_tokens=1100,
        stream_cb=stream_cb,
    )

    normalized_answer = _normalize_citation_brackets(result.text)
    indices = extract_citation_indices(normalized_answer)
    citations: list[Citation] = []
    for idx in indices:
        if 1 <= idx <= len(results):
            item = results[idx - 1]
            citations.append(
                Citation(
                    index=idx,
                    url=item["url"],
                    title=item["title"],
                    excerpt=item["snippet"][:280],
                )
            )
    if not citations and results:
        for idx, item in enumerate(results[:3], start=1):
            if item["url"] and item["url"] in normalized_answer:
                citations.append(
                    Citation(
                        index=idx,
                        url=item["url"],
                        title=item["title"],
                        excerpt=item["snippet"][:280],
                    )
                )

    return {
        "web_results": results,
        "retrieval_empty": False,
        "answer": normalized_answer,
        "citations": citations,
        "token_count": state.get("token_count", 0) + result.total_tokens,
        "would_be_cost_usd": state.get("would_be_cost_usd", 0.0) + result.would_be_cost_usd,
    }


def report_agent_node(
    state: ChatGraphState,
    llm_client: LLMClient,
    storage: Optional[LocalStorage] = None,
    stream_cb: Optional[StreamCallback] = None,
) -> ChatGraphState:
    """Map-reduce over all chunks of attached files to produce a structured Markdown report."""
    user_id = state.get("user_id") or ""
    doc_ids = _state_doc_ids(state)
    versions = dict(state.get("document_versions") or {})
    if state.get("document_id") and state.get("document_version"):
        versions.setdefault(state["document_id"], state["document_version"])
    filenames = dict(state.get("document_filenames") or {})

    doc_batches: list[tuple[str, str, list[dict]]] = []
    for doc_id in doc_ids:
        _, chunks, stored_name = load_document_vectors(
            user_id=user_id,
            document_id=doc_id,
            version=versions.get(doc_id, "latest"),
            storage=storage,
        )
        fname = filenames.get(doc_id) or stored_name or doc_id
        enriched_list: list[dict] = []
        for c in chunks:
            enriched = dict(c)
            enriched["documentId"] = doc_id
            enriched["filename"] = fname
            enriched_list.append(enriched)
        if enriched_list:
            doc_batches.append((doc_id, fname, enriched_list))

    if not doc_batches:
        msg = "No indexed chunks are available in the attached file(s) to generate a report."
        if stream_cb:
            stream_cb(msg)
        return {"answer": msg, "citations": [], "retrieval_empty": True}

    group_size = 8
    section_summaries: list[str] = []
    total_tokens = state.get("token_count", 0)
    total_cost = state.get("would_be_cost_usd", 0.0)

    for _, fname, doc_chunks in doc_batches:
        for start in range(0, len(doc_chunks), group_size):
            group = doc_chunks[start : start + group_size]
            excerpts = "\n\n".join(
                f"({(c.get('filename') + ' · ') if c.get('filename') else ''}{c.get('section') or 'Page ' + str(c['page'])}, chunk {c['chunkId']}): {c['text']}"
                for c in group
            )
            map_res = llm_client.chat_completion(
                messages=[
                    {
                        "role": "user",
                        "content": REPORT_MAP_PROMPT.format(filename=fname, excerpts=excerpts),
                    }
                ],
                fast=True,
                temperature=0.2,
                max_tokens=500,
            )
            summary_text = map_res.text.strip()
            if len(doc_batches) > 1:
                section_summaries.append(f"[File: {fname}]\n{summary_text}")
            else:
                section_summaries.append(summary_text)
            total_tokens += map_res.total_tokens
            total_cost += map_res.would_be_cost_usd

    if len(doc_batches) > 1:
        reduce_prompt = REPORT_MULTI_REDUCE_PROMPT.format(
            filenames=", ".join(fname for _, fname, _ in doc_batches),
            question=state.get("standalone_question") or state["question"],
            summaries="\n\n---\n\n".join(section_summaries),
        )
    else:
        reduce_prompt = REPORT_REDUCE_PROMPT.format(
            summaries="\n\n---\n\n".join(section_summaries)
        )
    reduce_res = llm_client.chat_completion(
        messages=[{"role": "user", "content": reduce_prompt}],
        fast=False,
        temperature=0.2,
        max_tokens=1600,
        stream_cb=stream_cb,
    )
    total_tokens += reduce_res.total_tokens
    total_cost += reduce_res.would_be_cost_usd

    per_doc_citations: list[list[Citation]] = []
    for doc_id, _, doc_chunks in doc_batches:
        seen_pages: set[int] = set()
        doc_cits: list[Citation] = []
        for c in doc_chunks:
            page = int(c["page"])
            if page not in seen_pages:
                seen_pages.add(page)
                doc_cits.append(
                    Citation(
                        index=0,
                        filename=c.get("filename") or None,
                        documentId=doc_id or None,
                        page=page,
                        section=c.get("section", f"Page {page}"),
                        chunkId=c["chunkId"],
                        excerpt=c["text"][:220],
                    )
                )
        per_doc_citations.append(doc_cits)

    max_citations = min(12, max(8, 4 * len(doc_batches)))
    citations: list[Citation] = []
    round_idx = 0
    while len(citations) < max_citations:
        added = False
        for doc_cits in per_doc_citations:
            if round_idx < len(doc_cits) and len(citations) < max_citations:
                cit = doc_cits[round_idx]
                citations.append(cit.model_copy(update={"index": len(citations) + 1}))
                added = True
        if not added:
            break
        round_idx += 1

    return {
        "answer": reduce_res.text,
        "citations": citations,
        "retrieval_empty": False,
        "token_count": total_tokens,
        "would_be_cost_usd": total_cost,
    }


def direct_reply_node(
    state: ChatGraphState,
    llm_client: LLMClient,
    stream_cb: Optional[StreamCallback] = None,
) -> ChatGraphState:
    """Handle deterministic meta replies or conversational chitchat without retrieval."""
    direct_answer = state.get("direct_answer")
    if direct_answer:
        if stream_cb:
            stream_cb(direct_answer)
        return {
            "answer": direct_answer,
            "citations": [],
        }

    result = llm_client.chat_completion(
        messages=[
            {"role": "system", "content": CHITCHAT_PROMPT},
            {"role": "user", "content": state["question"]},
        ],
        fast=True,
        temperature=0.5,
        max_tokens=200,
        stream_cb=stream_cb,
    )
    return {
        "answer": result.text,
        "citations": [],
        "token_count": state.get("token_count", 0) + result.total_tokens,
        "would_be_cost_usd": state.get("would_be_cost_usd", 0.0) + result.would_be_cost_usd,
    }


_VALIDATOR_JUDGE_PROMPT = """You are a strict factual grounding verifier.
Given the retrieved document chunks and an assistant's draft answer:
1. Extract every factual claim from the draft answer (numbers, names, dates, definitions, specifications, lists, table entries, and relationships).
2. Verify each claim against the FULL text of the retrieved chunks below.
3. Arithmetic exception: a computed number is PASS ONLY if ALL input numbers appear in the cited chunks AND the calculation is explicitly shown in the same sentence (e.g. "$500 + ($40 x 12) = $980 [1]"); otherwise computed numbers are FAIL.
4. Any claim, modifier, vendor name, or elaboration not explicitly supported by a retrieved chunk is FAIL. Any factual sentence missing a valid [n] citation marker is FAIL.

Return strict JSON only:
{{"claims": [{{"claim": "...", "chunkIndex": 1, "verdict": "PASS|FAIL", "reason": "..."}}]}}

Retrieved chunks:
{chunks}

Draft answer:
{answer}"""


def _verify_claims_against_chunks(
    answer: str,
    chunks: list[RetrievedChunk],
    llm_client: LLMClient,
) -> tuple[list[str], int, float]:
    """Run one batched fast LLM-as-judge call against full chunk texts.

    Returns ``(failing_claims, tokens_used, cost_usd)``.
    """
    full_chunks_text = "\n\n".join(
        f"[{i}] ({c.section or f'Page {c.page}'}, chunk {c.chunkId}): {c.text}"
        for i, c in enumerate(chunks, start=1)
    )
    prompt = _VALIDATOR_JUDGE_PROMPT.format(chunks=full_chunks_text, answer=answer)
    primary = (os.environ.get("LLM_PRIMARY_PROVIDER") or "groq").lower()
    judge_provider = "gemini" if primary == "groq" else "groq"

    try:
        res = llm_client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            fast=True,
            temperature=0.0,
            max_tokens=500,
            provider_override=judge_provider,
            response_format_json=True,
        )
    except Exception:
        # If cross-provider judge hits transient 429/error, fall back to local fast model
        try:
            res = llm_client.chat_completion(
                messages=[{"role": "user", "content": prompt}],
                fast=True,
                temperature=0.0,
                max_tokens=500,
                response_format_json=True,
            )
        except Exception:
            return [], 0, 0.0

    cleaned = res.text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(
            r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL
        ).strip()
    try:
        data = json.loads(cleaned)
        claims = data.get("claims", [])
    except (json.JSONDecodeError, TypeError, ValueError):
        return [], res.total_tokens, res.would_be_cost_usd

    failing: list[str] = []
    for item in claims:
        if not isinstance(item, dict):
            continue
        verdict = str(item.get("verdict", "")).upper().strip()
        if verdict == "FAIL":
            claim_txt = str(item.get("claim", "")).strip()
            reason = str(item.get("reason", "")).strip()
            if claim_txt:
                failing.append(f"{claim_txt} ({reason})" if reason else claim_txt)
    return failing, res.total_tokens, res.would_be_cost_usd


def validator_node(
    state: ChatGraphState,
    llm_client: Optional[LLMClient] = None,
    reset_cb: Optional[Callable[[], None]] = None,
    stream_cb: Optional[StreamCallback] = None,
) -> ChatGraphState:
    """Verify grounding & citations against FULL chunk text; retry surgically once, else honest fallback."""
    route = state.get("route", AgentRoute.DOC_QA.value)
    answer = (state.get("answer") or "").strip()
    citations = state.get("citations") or []
    retrieval_empty = bool(state.get("retrieval_empty", False))
    retry_count = int(state.get("retry_count", 0))
    chunks = state.get("retrieved_chunks") or []

    if route in (AgentRoute.CHITCHAT.value, AgentRoute.REPORT.value):
        return {"needs_retry": False}

    if route == AgentRoute.WEB_QA.value and retrieval_empty:
        return {"needs_retry": False}

    if retrieval_empty:
        lower = answer.lower()
        is_refusal = any(marker in lower for marker in _REFUSAL_MARKERS)
        if not is_refusal:
            fallback = (
                "I could not find relevant web results to answer that question."
                if route == AgentRoute.WEB_QA.value
                else "I could not find information about that in the uploaded file."
            )
            if reset_cb:
                reset_cb()
            if stream_cb:
                stream_cb(fallback)
            return {"answer": fallback, "citations": [], "needs_retry": False}
        return {"needs_retry": False}

    # Accept an honest refusal even when tangential chunks were retrieved
    if any(marker in answer.lower() for marker in _REFUSAL_MARKERS):
        return {"citations": [], "needs_retry": False}

    failing_claims: list[str] = []
    extra_tokens = 0
    extra_cost = 0.0

    has_valid_citations = len(citations) > 0 and bool(answer)
    if not has_valid_citations:
        failing_claims.append("Answer is missing valid inline [n] citations to retrieved sources.")
    elif route == AgentRoute.DOC_QA.value and chunks and llm_client is not None:
        failing_claims, extra_tokens, extra_cost = _verify_claims_against_chunks(
            answer=answer,
            chunks=chunks,
            llm_client=llm_client,
        )

    if not failing_claims:
        return {
            "needs_retry": False,
            "failing_claims": [],
            "token_count": state.get("token_count", 0) + extra_tokens,
            "would_be_cost_usd": state.get("would_be_cost_usd", 0.0) + extra_cost,
        }

    if retry_count < 1:
        if reset_cb:
            reset_cb()
        return {
            "retry_count": retry_count + 1,
            "needs_retry": True,
            "previous_answer": answer,
            "failing_claims": failing_claims,
            "token_count": state.get("token_count", 0) + extra_tokens,
            "would_be_cost_usd": state.get("would_be_cost_usd", 0.0) + extra_cost,
        }

    fallback = (
        "I could not find relevant web results to answer that question."
        if route == AgentRoute.WEB_QA.value
        else "I could not find information about that in the uploaded file."
    )
    if reset_cb:
        reset_cb()
    if stream_cb:
        stream_cb(fallback)
    return {
        "answer": fallback,
        "citations": [],
        "needs_retry": False,
        "failing_claims": failing_claims,
        "token_count": state.get("token_count", 0) + extra_tokens,
        "would_be_cost_usd": state.get("would_be_cost_usd", 0.0) + extra_cost,
    }


def maybe_update_summary(
    previous_summary: str,
    recent_messages: list[dict[str, str]],
    llm_client: LLMClient,
) -> str:
    """Summarize older messages into a concise running summary."""
    formatted = "\n".join(f"{m['role'].upper()}: {m['text']}" for m in recent_messages)
    prompt = SUMMARY_PROMPT.format(
        previous_summary=previous_summary or "None",
        recent_messages=formatted,
    )
    res = llm_client.chat_completion(
        messages=[{"role": "user", "content": prompt}],
        fast=True,
        temperature=0.1,
        max_tokens=220,
    )
    return res.text.strip()
