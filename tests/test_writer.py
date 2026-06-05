"""Tests for the writer node — LLM calls mocked."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.graph.nodes.writer import _format_chunks, writer_node
from app.graph.state import AgentState


class TestWriterNode:
    """Tests for the writer node."""

    @pytest.mark.asyncio
    async def test_writer_generates_report(self) -> None:
        """Writer should generate a draft report."""
        mock_response = MagicMock()
        mock_response.text = "# Report\n\nThis is a test report [1].\n\n## References\n[1] Source"
        mock_response.total_tokens = 500

        with patch("app.graph.nodes.writer.LLMClient") as mock_cls:
            mock_llm = MagicMock()
            mock_llm.generate = AsyncMock(return_value=mock_response)
            mock_llm.close = AsyncMock()
            mock_cls.return_value = mock_llm

            state = AgentState(
                topic="attention",
                sub_questions=["Q1?"],
                retrieved_chunks=[{"text": "chunk", "source": "a.pdf", "page": "0", "score": "0.9"}],
                iteration=0,
            )
            result = await writer_node(state)

            assert "Report" in result["draft_report"]
            assert result["iteration"] == 0

    @pytest.mark.asyncio
    async def test_writer_revision_mode(self) -> None:
        """Writer should use revision prompt when iteration > 0."""
        mock_response = MagicMock()
        mock_response.text = "# Revised Report\n\nImproved content."
        mock_response.total_tokens = 600

        with patch("app.graph.nodes.writer.LLMClient") as mock_cls:
            mock_llm = MagicMock()
            mock_llm.generate = AsyncMock(return_value=mock_response)
            mock_llm.close = AsyncMock()
            mock_cls.return_value = mock_llm

            state = AgentState(
                topic="attention",
                sub_questions=["Q1?"],
                retrieved_chunks=[],
                draft_report="Old draft",
                critic_score=5.0,
                critic_feedback="Needs more detail.",
                iteration=1,
            )
            result = await writer_node(state)

            assert "Revised" in result["draft_report"]


class TestFormatChunks:
    """Tests for chunk formatting."""

    def test_format_with_chunks(self) -> None:
        chunks = [
            {"text": "Hello world", "source": "a.pdf", "page": "0"},
            {"text": "Foo bar", "source": "b.pdf", "page": "1"},
        ]
        result = _format_chunks(chunks)
        assert "[1]" in result
        assert "[2]" in result
        assert "a.pdf" in result

    def test_format_empty(self) -> None:
        assert "No source material" in _format_chunks([])
