"""
graph.py – Stateful Multi-Agent Graph definition using LangGraph.

Assembles the five agent nodes into a directed graph with:
  • Standard edges for the happy path
  • A conditional edge from the Auditor that implements the Verification Loop:
      – approved    → QA (or END if no question)
      – needs_retry → Extractor  (up to MAX_AUDIT_RETRIES times)
      – failed      → END (error propagated in state)

Entry point:  `build_graph()` → returns a compiled LangGraph application.
Run with:     `app.invoke({"image_path": "...", "user_question": "..."})`
"""

from __future__ import annotations

import logging

from langgraph.graph import StateGraph, END

from schemas import AuditStatus, GraphState, GraphStateDict
from agents import (
    ingestion_node,
    router_agent,
    extractor_agent,
    auditor_agent,
    qa_agent,
)
from config import MAX_AUDIT_RETRIES

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Routing / conditional edge functions
# ─────────────────────────────────────────────────────────────────────────────

def _route_after_ingestion(state: dict) -> str:
    """Abort early if ingestion failed."""
    if state.get("error"):
        logger.error("Ingestion failed; terminating graph.")
        return END
    return "router"


def _route_after_audit(state: dict) -> str:
    """
    Implement the Verification Loop:
      • approved    → proceed to QA (or directly to END if no question)
      • needs_retry → back to Extractor (if retries remain)
      • failed      → END with error
    """
    audit = state.get("audit_result")
    if audit is None:
        return END

    # audit may be a dict or Pydantic model depending on LangGraph version
    status  = audit.get("status") if isinstance(audit, dict) else audit.status
    retries = state.get("audit_retries", 0)

    if status == AuditStatus.APPROVED or status == "approved":
        if state.get("user_question"):
            return "qa"
        return END

    if status == AuditStatus.NEEDS_RETRY or status == "needs_retry":
        if retries < MAX_AUDIT_RETRIES:
            logger.info(
                "Audit requested re-extraction (retry %d / %d).",
                retries, MAX_AUDIT_RETRIES,
            )
            return "extractor"
        else:
            logger.warning(
                "Max retries (%d) exceeded; terminating.", MAX_AUDIT_RETRIES
            )
            return END

    # AuditStatus.FAILED or anything unexpected
    return END


# ─────────────────────────────────────────────────────────────────────────────
# Graph assembly
# ─────────────────────────────────────────────────────────────────────────────

def build_graph():
    """
    Build and compile the LangGraph multi-agent workflow.

    Graph topology
    ──────────────
    START
      │
      ▼
    ingestion ──(error?)──► END
      │
      ▼
    router
      │
      ▼
    extractor ◄────────────────────────────┐
      │                                    │
      ▼                                    │ (needs_retry & retries < MAX)
    auditor ──(approved)──► qa ──► END    │
      │                                    │
      └──────────────────────────────────► ┘
      │ (failed or retries exhausted)
      ▼
     END
    """
    # LangGraph requires the state schema as a TypedDict or dict-based class.
    # We use GraphState (Pydantic) but pass it as `dict` since LangGraph
    # serialises state as plain dicts between nodes.

    workflow = StateGraph(GraphStateDict)

    # ── Add nodes ─────────────────────────────────────────────────────────────
    workflow.add_node("ingestion", ingestion_node)
    workflow.add_node("router",    router_agent)
    workflow.add_node("extractor", extractor_agent)
    workflow.add_node("auditor",   auditor_agent)
    workflow.add_node("qa",        qa_agent)

    # ── Entry point ───────────────────────────────────────────────────────────
    workflow.set_entry_point("ingestion")

    # ── Edges ─────────────────────────────────────────────────────────────────
    workflow.add_conditional_edges(
        "ingestion",
        _route_after_ingestion,
        {"router": "router", END: END},
    )
    workflow.add_edge("router",    "extractor")
    workflow.add_edge("extractor", "auditor")

    # The Verification Loop lives here:
    workflow.add_conditional_edges(
        "auditor",
        _route_after_audit,
        {
            "extractor": "extractor",
            "qa":        "qa",
            END:         END,
        },
    )
    workflow.add_edge("qa", END)

    app = workflow.compile()
    logger.info("LangGraph compiled successfully.")
    return app
