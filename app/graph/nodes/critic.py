"""Critic node: scores the draft report and provides revision feedback.

Evaluates the draft on three axes (completeness, accuracy, citation quality),
averages the scores, and extracts improvement suggestions.
"""

from __future__ import annotations

import json
import re
import time

import structlog

from app.config import get_settings
from app.graph.state import AgentState
from app.metrics import AGENT_NODE_DURATION
from app.tools.llm_client import LLMClient

logger = structlog.stdlib.get_logger(__name__)

_CRITIC_PROMPT = """You are a research report critic. Evaluate the following draft report on the given topic.

# Research Topic
{topic}

# Draft Report
{draft}

# Evaluation Criteria
Rate each criterion from 1 to 10:
1. **Completeness**: Does the report cover all aspects of the topic?
2. **Accuracy**: Are the claims well-supported and technically correct?
3. **Citation Quality**: Are sources properly cited with inline references?

Return a JSON object:
{{
    "completeness": <1-10>,
    "accuracy": <1-10>,
    "citation_quality": <1-10>,
    "feedback": "<specific suggestions for improvement>"
}}

Return ONLY the JSON object, no other text."""


async def critic_node(state: AgentState) -> AgentState:
    """Evaluate the draft report and provide feedback.

    Args:
        state: Current agent state with 'draft_report' populated.

    Returns:
        Updated state with 'critic_score' and 'critic_feedback' populated,
        and 'iteration' incremented.
    """
    start = time.monotonic()
    topic = state.get("topic", "")
    draft = state.get("draft_report", "")
    iteration = state.get("iteration", 0)

    logger.info("critic_start", topic=topic, iteration=iteration)

    settings = get_settings()
    llm = LLMClient(settings=settings, max_retries=3)

    try:
        prompt = _CRITIC_PROMPT.format(topic=topic, draft=draft)
        response = await llm.generate(prompt, temperature=0.2, json_mode=True)

        score, feedback = _parse_critic_response(response.text)

        elapsed = time.monotonic() - start
        AGENT_NODE_DURATION.labels(node="critic").observe(elapsed)

        logger.info(
            "critic_complete",
            iteration=iteration,
            score=score,
            feedback_length=len(feedback),
            duration=round(elapsed, 3),
        )

        return AgentState(
            topic=topic,
            sub_questions=state.get("sub_questions", []),
            search_results=state.get("search_results", []),
            retrieved_chunks=state.get("retrieved_chunks", []),
            draft_report=draft,
            critic_score=score,
            critic_feedback=feedback,
            iteration=iteration + 1,
            error_count=state.get("error_count", 0),
            last_error=None,
        )

    except Exception as exc:
        logger.error("critic_error", iteration=iteration, error=str(exc))
        elapsed = time.monotonic() - start
        AGENT_NODE_DURATION.labels(node="critic").observe(elapsed)

        # On error, give a passing score to avoid infinite loops.
        return AgentState(
            topic=topic,
            sub_questions=state.get("sub_questions", []),
            search_results=state.get("search_results", []),
            retrieved_chunks=state.get("retrieved_chunks", []),
            draft_report=draft,
            critic_score=10.0,
            critic_feedback=f"Critic evaluation failed: {exc}",
            iteration=iteration + 1,
            error_count=state.get("error_count", 0) + 1,
            last_error=str(exc),
        )
    finally:
        await llm.close()


def _parse_critic_response(text: str) -> tuple[float, str]:
    """Parse the critic's JSON response into score and feedback."""
    # Try JSON parsing.
    try:
        data = json.loads(text)
        return _extract_from_dict(data)
    except json.JSONDecodeError:
        pass

    # Fallback: find JSON in the response.
    json_match = re.search(r'\{[^}]+\}', text, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group())
            return _extract_from_dict(data)
        except json.JSONDecodeError:
            pass

    # Last resort: try to extract numbers.
    numbers = re.findall(r'\b(\d+(?:\.\d+)?)\b', text)
    if numbers:
        scores = [float(n) for n in numbers if 1 <= float(n) <= 10]
        if scores:
            avg = sum(scores[:3]) / min(len(scores), 3)
            return avg, text

    # Complete fallback.
    logger.warning("critic_parse_failed", text=text[:200])
    return 7.0, "Unable to parse critic response."


def _extract_from_dict(data: dict[str, object]) -> tuple[float, str]:
    """Extract score and feedback from a parsed JSON dict."""
    completeness = _safe_float(data.get("completeness"), 5.0)
    accuracy = _safe_float(data.get("accuracy"), 5.0)
    citation_quality = _safe_float(data.get("citation_quality"), 5.0)
    avg_score = (completeness + accuracy + citation_quality) / 3.0

    feedback = str(data.get("feedback", "No specific feedback provided."))

    return round(avg_score, 2), feedback


def _safe_float(value: object, default: float = 0.0) -> float:
    """Safely convert a value to float."""
    if value is None:
        return default
    try:
        return float(str(value))
    except (ValueError, TypeError):
        return default
