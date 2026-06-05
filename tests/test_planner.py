"""Tests for the planner node — LLM calls mocked."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.graph.nodes.planner import _parse_sub_questions, planner_node
from app.graph.state import AgentState


class TestPlannerNode:
    """Tests for the planner node."""

    @pytest.mark.asyncio
    async def test_planner_generates_sub_questions(self) -> None:
        """Planner should decompose topic into sub-questions."""
        mock_response = MagicMock()
        mock_response.text = '{"sub_questions": ["Q1?", "Q2?", "Q3?"]}'

        with patch("app.graph.nodes.planner.LLMClient") as mock_cls:
            mock_llm = MagicMock()
            mock_llm.generate = AsyncMock(return_value=mock_response)
            mock_llm.close = AsyncMock()
            mock_cls.return_value = mock_llm

            state = AgentState(topic="attention mechanisms")
            result = await planner_node(state)

            assert result["sub_questions"] == ["Q1?", "Q2?", "Q3?"]
            assert result["topic"] == "attention mechanisms"
            assert result["iteration"] == 0

    @pytest.mark.asyncio
    async def test_planner_fallback_on_error(self) -> None:
        """Planner should use fallback questions on LLM error."""
        with patch("app.graph.nodes.planner.LLMClient") as mock_cls:
            mock_llm = MagicMock()
            mock_llm.generate = AsyncMock(side_effect=RuntimeError("API down"))
            mock_llm.close = AsyncMock()
            mock_cls.return_value = mock_llm

            state = AgentState(topic="transformers")
            result = await planner_node(state)

            assert len(result["sub_questions"]) >= 1
            assert result["error_count"] == 1


class TestParseSubQuestions:
    """Tests for the JSON parsing logic."""

    def test_valid_json(self) -> None:
        text = '{"sub_questions": ["Q1?", "Q2?"]}'
        assert _parse_sub_questions(text, "topic") == ["Q1?", "Q2?"]

    def test_json_in_text(self) -> None:
        text = 'Here are the questions: {"sub_questions": ["Q1?", "Q2?"]}'
        assert _parse_sub_questions(text, "topic") == ["Q1?", "Q2?"]

    def test_numbered_list_fallback(self) -> None:
        text = "1. What is X?\n2. How does Y work?\n3. Why is Z important?"
        result = _parse_sub_questions(text, "topic")
        assert len(result) == 3

    def test_complete_fallback(self) -> None:
        text = "No questions here."
        result = _parse_sub_questions(text, "topic")
        assert len(result) >= 3  # Generic fallback questions.

    def test_max_5_questions(self) -> None:
        qs = [f"Q{i}?" for i in range(10)]
        text = json.dumps({"sub_questions": qs})
        result = _parse_sub_questions(text, "topic")
        assert len(result) <= 5


# Need json import for the last test.
import json  # noqa: E402
