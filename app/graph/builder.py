"""LangGraph compilation and graph construction.

Builds the agent graph:
  START → planner → searcher → retriever → writer → critic
                                             ↑              ↓
                                             └── (revise) ──┘
                                             critic → (accept) → END
"""

from __future__ import annotations

from typing import Any

import structlog
from langgraph.graph import END, StateGraph

from app.graph.edges import should_revise
from app.graph.nodes.critic import critic_node
from app.graph.nodes.planner import planner_node
from app.graph.nodes.retriever import retriever_node
from app.graph.nodes.searcher import searcher_node
from app.graph.nodes.writer import writer_node
from app.graph.state import AgentState

logger = structlog.stdlib.get_logger(__name__)


def _finalize(state: AgentState) -> AgentState:
    """Final node: copies draft_report to final_report."""
    return AgentState(
        topic=state.get("topic", ""),
        sub_questions=state.get("sub_questions", []),
        search_results=state.get("search_results", []),
        retrieved_chunks=state.get("retrieved_chunks", []),
        draft_report=state.get("draft_report", ""),
        critic_score=state.get("critic_score", 0.0),
        critic_feedback=state.get("critic_feedback", ""),
        iteration=state.get("iteration", 0),
        final_report=state.get("draft_report", ""),
        error_count=state.get("error_count", 0),
        last_error=state.get("last_error"),
    )


def build_graph() -> StateGraph[AgentState]:
    """Build and compile the research agent graph.

    Returns:
        A compiled LangGraph StateGraph ready for invocation.
    """
    logger.info("building_agent_graph")

    graph = StateGraph(AgentState)

    # Add nodes.
    graph.add_node("planner", planner_node)
    graph.add_node("searcher", searcher_node)
    graph.add_node("retriever", retriever_node)
    graph.add_node("writer", writer_node)
    graph.add_node("critic", critic_node)
    graph.add_node("finalize", _finalize)

    # Linear flow: START → planner → searcher → retriever → writer → critic
    graph.set_entry_point("planner")
    graph.add_edge("planner", "searcher")
    graph.add_edge("searcher", "retriever")
    graph.add_edge("retriever", "writer")
    graph.add_edge("writer", "critic")

    # Conditional: critic → revise (back to writer) or accept (to finalize)
    graph.add_conditional_edges(
        "critic",
        should_revise,
        {
            "revise": "writer",
            "accept": "finalize",
        },
    )

    # finalize → END
    graph.add_edge("finalize", END)

    logger.info("agent_graph_built")
    return graph


def compile_graph() -> Any:
    """Build and compile the graph, returning the runnable.

    Returns:
        A compiled LangGraph runnable that can be invoked with AgentState.
    """
    graph = build_graph()
    compiled = graph.compile()
    logger.info("agent_graph_compiled")
    return compiled
