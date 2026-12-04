"""LangGraph StateGraph runtime wiring Router -> Agent -> Validator."""

from __future__ import annotations

from typing import Callable, Optional

from langgraph.graph import END, START, StateGraph

from chat.agents import (
    ChatGraphState,
    direct_reply_node,
    doc_agent_node,
    report_agent_node,
    rewrite_node,
    router_node,
    validator_node,
    web_agent_node,
)
from shared.llm import LLMClient, StreamCallback
from shared.models import AgentRoute
from shared.storage import LocalStorage


def build_chat_graph(
    llm_client: Optional[LLMClient] = None,
    storage: Optional[LocalStorage] = None,
    stream_cb: Optional[StreamCallback] = None,
    reset_cb: Optional[Callable[[], None]] = None,
):
    """Construct and compile the LangGraph runtime for QuickAnswer 2.0."""
    client = llm_client or LLMClient()

    graph = StateGraph(ChatGraphState)

    graph.add_node("rewrite", lambda state: rewrite_node(state, client))
    graph.add_node("router", lambda state: router_node(state, client))
    graph.add_node("doc_agent", lambda state: doc_agent_node(state, client, storage=storage, stream_cb=stream_cb))
    graph.add_node("web_agent", lambda state: web_agent_node(state, client, stream_cb=stream_cb))
    graph.add_node("report_agent", lambda state: report_agent_node(state, client, storage=storage, stream_cb=stream_cb))
    graph.add_node("direct_reply", lambda state: direct_reply_node(state, client, stream_cb=stream_cb))
    graph.add_node(
        "validator",
        lambda state: validator_node(state, llm_client=client, reset_cb=reset_cb, stream_cb=stream_cb),
    )

    graph.add_edge(START, "rewrite")
    graph.add_edge("rewrite", "router")

    def route_selector(state: ChatGraphState) -> str:
        route = state.get("route", AgentRoute.DOC_QA.value)
        mapping = {
            AgentRoute.DOC_QA.value: "doc_agent",
            AgentRoute.WEB_QA.value: "web_agent",
            AgentRoute.REPORT.value: "report_agent",
            AgentRoute.CHITCHAT.value: "direct_reply",
        }
        return mapping.get(route, "doc_agent")

    graph.add_conditional_edges(
        "router",
        route_selector,
        {
            "doc_agent": "doc_agent",
            "web_agent": "web_agent",
            "report_agent": "report_agent",
            "direct_reply": "direct_reply",
        },
    )

    graph.add_edge("doc_agent", "validator")
    graph.add_edge("web_agent", "validator")
    graph.add_edge("report_agent", "validator")
    graph.add_edge("direct_reply", "validator")

    def validator_branch(state: ChatGraphState) -> str:
        if state.get("needs_retry"):
            route = state.get("route", AgentRoute.DOC_QA.value)
            return "web_agent" if route == AgentRoute.WEB_QA.value else "doc_agent"
        return END

    graph.add_conditional_edges(
        "validator",
        validator_branch,
        {
            "doc_agent": "doc_agent",
            "web_agent": "web_agent",
            END: END,
        },
    )

    return graph.compile()
