"""Planner node: decomposes a research topic into sub-questions.

Uses the LLM to break down a broad research topic into 3-5 focused
sub-questions that guide the search and retrieval phases.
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

_PLANNER_PROMPT = """You are a research planning assistant. Given a research topic, decompose it into 3-5 specific, searchable sub-questions that would comprehensively cover the topic.

Research Topic: {topic}

Return a JSON object with a single key "sub_questions" containing a list of strings. Example:
{{"sub_questions": ["What are the key approaches to X?", "How does Y compare to Z?", "What are recent advances in W?"]}}

Return ONLY the JSON object, no other text."""


async def planner_node(state: AgentState) -> AgentState:
    """Decompose the research topic into sub-questions.

    Args:
        state: Current agent state with 'topic' field.

    Returns:
        Updated state with 'sub_questions' populated.
    """
    start = time.monotonic()
    topic = state["topic"]
    logger.info("planner_start", topic=topic)

    settings = get_settings()
    llm = LLMClient(settings=settings, max_retries=3)

    try:
        prompt = _PLANNER_PROMPT.format(topic=topic)
        response = await llm.generate(prompt, temperature=0.3, json_mode=True)

        sub_questions = _parse_sub_questions(response.text, topic)

        elapsed = time.monotonic() - start
        AGENT_NODE_DURATION.labels(node="planner").observe(elapsed)

        logger.info(
            "planner_complete",
            topic=topic,
            num_questions=len(sub_questions),
            duration=round(elapsed, 3),
        )

        return AgentState(
            topic=topic,
            sub_questions=sub_questions,
            iteration=0,
            error_count=state.get("error_count", 0),
            last_error=None,
        )

    except Exception as exc:
        logger.error("planner_error", topic=topic, error=str(exc))
        elapsed = time.monotonic() - start
        AGENT_NODE_DURATION.labels(node="planner").observe(elapsed)

        # Fallback: use the topic as a single question.
        return AgentState(
            topic=topic,
            sub_questions=[f"What are the recent advances in {topic}?"],
            iteration=0,
            error_count=state.get("error_count", 0) + 1,
            last_error=str(exc),
        )
    finally:
        await llm.close()


def _parse_sub_questions(text: str, topic: str) -> list[str]:
    """Parse sub-questions from LLM response with fallbacks."""
    # Try JSON parsing first.
    try:
        data = json.loads(text)
        if isinstance(data, dict) and "sub_questions" in data:
            questions = data["sub_questions"]
            if isinstance(questions, list) and all(isinstance(q, str) for q in questions):
                return questions[:5]
    except json.JSONDecodeError:
        pass

    # Fallback: regex to find JSON in the response.
    json_match = re.search(r'\{[^}]+\}', text, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group())
            if isinstance(data, dict) and "sub_questions" in data:
                return list(data["sub_questions"][:5])
        except json.JSONDecodeError:
            pass

    # Fallback: extract numbered/bulleted lines.
    lines = text.strip().split("\n")
    questions = []
    for line in lines:
        cleaned = re.sub(r'^[\d\.\-\*\s]+', '', line).strip()
        if cleaned and "?" in cleaned:
            questions.append(cleaned)

    if questions:
        return questions[:5]

    # Last resort: generate generic sub-questions.
    return [
        f"What are the key approaches in {topic}?",
        f"What are recent advances in {topic}?",
        f"What are the main challenges in {topic}?",
    ]
