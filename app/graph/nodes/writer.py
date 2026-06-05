"""Writer node: synthesizes a cited research report from retrieved chunks.

Constructs a synthesis prompt with topic, sub-questions, and retrieved
chunks, then calls the LLM to generate a markdown report with inline
citations and a reference list.
"""

from __future__ import annotations

import time

import structlog

from app.config import get_settings
from app.graph.state import AgentState
from app.metrics import AGENT_ITERATIONS_TOTAL, AGENT_NODE_DURATION
from app.tools.llm_client import LLMClient

logger = structlog.stdlib.get_logger(__name__)

_WRITER_PROMPT = """You are a research report writer. Write a comprehensive, well-structured markdown report on the given topic using the provided source material.

# Research Topic
{topic}

# Sub-Questions to Address
{sub_questions}

# Source Material
{chunks}

# Instructions
1. Write a detailed report (800-1500 words) that addresses all sub-questions.
2. Use markdown formatting: headers (##), bullet points, bold for key terms.
3. Add inline citations like [1], [2], etc. referencing the source material.
4. End with a "## References" section listing all cited sources.
5. Be specific, technical, and informative. Avoid vague statements.
6. Synthesize information across multiple sources when possible.

Write the report now:"""

_REVISION_PROMPT = """You are a research report writer. Revise the following draft based on the critic's feedback.

# Research Topic
{topic}

# Previous Draft
{draft}

# Critic Feedback (Score: {score}/10)
{feedback}

# Source Material
{chunks}

# Instructions
1. Address ALL points in the critic's feedback.
2. Maintain inline citations [1], [2], etc.
3. Keep the "## References" section updated.
4. Improve clarity, accuracy, and completeness.
5. Target 800-1500 words.

Write the revised report now:"""


async def writer_node(state: AgentState) -> AgentState:
    """Generate or revise the research report.

    On first iteration (iteration=0): writes from scratch.
    On subsequent iterations: revises based on critic feedback.

    Args:
        state: Current agent state with retrieved chunks and optionally
               draft_report + critic_feedback for revisions.

    Returns:
        Updated state with 'draft_report' populated.
    """
    start = time.monotonic()
    topic = state.get("topic", "")
    iteration = state.get("iteration", 0)
    chunks = state.get("retrieved_chunks", [])

    logger.info("writer_start", topic=topic, iteration=iteration)

    settings = get_settings()
    llm = LLMClient(settings=settings, max_retries=3)

    try:
        # Format chunks for the prompt.
        chunks_text = _format_chunks(chunks)
        sub_questions_text = "\n".join(
            f"- {q}" for q in state.get("sub_questions", [])
        )

        # Choose prompt based on iteration.
        if iteration == 0 or "draft_report" not in state:
            prompt = _WRITER_PROMPT.format(
                topic=topic,
                sub_questions=sub_questions_text,
                chunks=chunks_text,
            )
        else:
            prompt = _REVISION_PROMPT.format(
                topic=topic,
                draft=state.get("draft_report", ""),
                score=state.get("critic_score", 0),
                feedback=state.get("critic_feedback", "No feedback provided."),
                chunks=chunks_text,
            )

        response = await llm.generate(prompt, max_tokens=2048, temperature=0.3)
        draft = response.text.strip()

        elapsed = time.monotonic() - start
        AGENT_NODE_DURATION.labels(node="writer").observe(elapsed)
        AGENT_ITERATIONS_TOTAL.inc()

        logger.info(
            "writer_complete",
            iteration=iteration,
            draft_length=len(draft),
            tokens=response.total_tokens,
            duration=round(elapsed, 3),
        )

        return AgentState(
            topic=topic,
            sub_questions=state.get("sub_questions", []),
            search_results=state.get("search_results", []),
            retrieved_chunks=chunks,
            draft_report=draft,
            iteration=iteration,
            error_count=state.get("error_count", 0),
            last_error=None,
        )

    except Exception as exc:
        logger.error("writer_error", iteration=iteration, error=str(exc))
        elapsed = time.monotonic() - start
        AGENT_NODE_DURATION.labels(node="writer").observe(elapsed)

        return AgentState(
            topic=topic,
            sub_questions=state.get("sub_questions", []),
            search_results=state.get("search_results", []),
            retrieved_chunks=chunks,
            draft_report=state.get("draft_report", f"# {topic}\n\nError generating report: {exc}"),
            iteration=iteration,
            error_count=state.get("error_count", 0) + 1,
            last_error=str(exc),
        )
    finally:
        await llm.close()


def _format_chunks(chunks: list[dict[str, str]]) -> str:
    """Format retrieved chunks as numbered source material."""
    if not chunks:
        return "No source material available."

    parts: list[str] = []
    for i, chunk in enumerate(chunks, 1):
        source = chunk.get("source", "Unknown")
        page = chunk.get("page", "?")
        text = chunk.get("text", "")
        parts.append(f"[{i}] Source: {source} (page {page})\n{text}\n")

    return "\n".join(parts)
