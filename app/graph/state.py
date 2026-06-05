"""Agent state definition for the LangGraph research pipeline.

Defines the shared state that flows through all nodes in the agent graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict


@dataclass
class PaperResult:
    """A paper found during the search phase."""

    title: str
    arxiv_id: str | None
    abstract: str
    authors: list[str]
    citation_count: int = 0
    pdf_path: str | None = None
    source: str = "arxiv"  # "arxiv" | "s2"


class AgentState(TypedDict, total=False):
    """Shared state for the research agent graph.

    Fields:
        topic: The research topic provided by the user.
        sub_questions: Decomposed sub-questions from the planner.
        search_results: Papers found by the searcher.
        retrieved_chunks: Text chunks retrieved via RAG.
        draft_report: Current draft of the research report.
        critic_score: Critic's average score (1-10).
        critic_feedback: Critic's improvement suggestions.
        iteration: Current writer-critic loop iteration.
        final_report: The accepted final report.
        error_count: Number of errors encountered.
        last_error: Most recent error message.
    """

    topic: str
    sub_questions: list[str]
    search_results: list[PaperResult]
    retrieved_chunks: list[dict[str, str]]
    draft_report: str
    critic_score: float
    critic_feedback: str
    iteration: int
    final_report: str
    error_count: int
    last_error: str | None
