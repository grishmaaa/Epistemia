"""Tests for the graph builder and edge functions."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from app.graph.edges import should_revise
from app.graph.state import AgentState


class TestShouldRevise:
    """Tests for the should_revise edge function."""

    def test_accept_when_score_above_threshold(self) -> None:
        """Should accept when critic score meets threshold."""
        with patch("app.graph.edges.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(critic_threshold=7.0, max_iterations=3)
            state = AgentState(critic_score=8.0, iteration=1)
            assert should_revise(state) == "accept"

    def test_accept_when_max_iterations(self) -> None:
        """Should accept when max iterations reached."""
        with patch("app.graph.edges.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(critic_threshold=7.0, max_iterations=3)
            state = AgentState(critic_score=5.0, iteration=3)
            assert should_revise(state) == "accept"

    def test_revise_when_score_below_threshold(self) -> None:
        """Should revise when score is below threshold."""
        with patch("app.graph.edges.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(critic_threshold=7.0, max_iterations=3)
            state = AgentState(critic_score=5.0, iteration=1)
            assert should_revise(state) == "revise"

    def test_accept_at_exact_threshold(self) -> None:
        """Should accept when score equals threshold exactly."""
        with patch("app.graph.edges.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(critic_threshold=7.0, max_iterations=3)
            state = AgentState(critic_score=7.0, iteration=1)
            assert should_revise(state) == "accept"


class TestGraphBuilder:
    """Tests for the graph builder."""

    def test_graph_compiles(self) -> None:
        """The graph should compile without errors."""
        from app.graph.builder import build_graph

        graph = build_graph()
        compiled = graph.compile()
        assert compiled is not None
