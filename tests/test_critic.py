"""Tests for the critic node — LLM calls mocked."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.graph.nodes.critic import _parse_critic_response, critic_node
from app.graph.state import AgentState


class TestCriticNode:
    """Tests for the critic node."""

    @pytest.mark.asyncio
    async def test_critic_scores_report(self) -> None:
        """Critic should return a score and feedback."""
        mock_response = MagicMock()
        mock_response.text = '{"completeness": 8, "accuracy": 7, "citation_quality": 9, "feedback": "Good report."}'

        with patch("app.graph.nodes.critic.LLMClient") as mock_cls:
            mock_llm = MagicMock()
            mock_llm.generate = AsyncMock(return_value=mock_response)
            mock_llm.close = AsyncMock()
            mock_cls.return_value = mock_llm

            state = AgentState(
                topic="attention",
                draft_report="# Report\nContent here.",
                iteration=0,
            )
            result = await critic_node(state)

            assert result["critic_score"] == 8.0
            assert result["critic_feedback"] == "Good report."
            assert result["iteration"] == 1  # Incremented.

    @pytest.mark.asyncio
    async def test_critic_passes_on_error(self) -> None:
        """Critic should give passing score on LLM error to avoid loops."""
        with patch("app.graph.nodes.critic.LLMClient") as mock_cls:
            mock_llm = MagicMock()
            mock_llm.generate = AsyncMock(side_effect=RuntimeError("API down"))
            mock_llm.close = AsyncMock()
            mock_cls.return_value = mock_llm

            state = AgentState(topic="test", draft_report="draft", iteration=0)
            result = await critic_node(state)

            assert result["critic_score"] == 10.0  # Passes to avoid loop.
            assert result["error_count"] == 1


class TestParseCriticResponse:
    """Tests for critic response parsing."""

    def test_valid_json(self) -> None:
        text = '{"completeness": 8, "accuracy": 7, "citation_quality": 6, "feedback": "Needs work."}'
        score, feedback = _parse_critic_response(text)
        assert score == 7.0
        assert feedback == "Needs work."

    def test_json_in_text(self) -> None:
        text = 'The evaluation: {"completeness": 9, "accuracy": 8, "citation_quality": 7, "feedback": "Good."}'
        score, _feedback = _parse_critic_response(text)
        assert score == 8.0

    def test_number_extraction_fallback(self) -> None:
        text = "Completeness: 8, Accuracy: 7, Citations: 6. Needs improvement."
        score, _feedback = _parse_critic_response(text)
        assert 6 <= score <= 8

    def test_complete_fallback(self) -> None:
        text = "This is not a valid response at all."
        score, _feedback = _parse_critic_response(text)
        assert score == 7.0  # Default fallback.
