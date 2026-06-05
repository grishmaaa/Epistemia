"""Conditional edge functions for the agent graph.

Controls the writer-critic revision loop based on the critic's score
and the maximum iteration count.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import structlog

from app.config import get_settings

if TYPE_CHECKING:
    from app.graph.state import AgentState

logger = structlog.stdlib.get_logger(__name__)


def should_revise(state: AgentState) -> str:
    """Decide whether to revise the draft or accept it.

    Returns:
        "accept" if the score meets the threshold or max iterations reached.
        "revise" if the draft needs improvement.
    """
    settings = get_settings()
    score = state.get("critic_score", 0.0)
    iteration = state.get("iteration", 0)
    threshold = settings.critic_threshold
    max_iter = settings.max_iterations

    if score >= threshold:
        logger.info(
            "critic_decision_accept",
            score=score,
            threshold=threshold,
            iteration=iteration,
        )
        return "accept"

    if iteration >= max_iter:
        logger.info(
            "critic_decision_max_iterations",
            score=score,
            threshold=threshold,
            iteration=iteration,
            max_iterations=max_iter,
        )
        return "accept"

    logger.info(
        "critic_decision_revise",
        score=score,
        threshold=threshold,
        iteration=iteration,
    )
    return "revise"
