"""Tests for the searcher node — all API calls mocked."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.graph.nodes.searcher import _deduplicate_papers, searcher_node
from app.graph.state import AgentState, PaperResult


class TestSearcherNode:
    """Tests for the searcher node."""

    @pytest.mark.asyncio
    async def test_searcher_returns_results(self) -> None:
        """Searcher should populate search_results."""
        mock_arxiv_paper = MagicMock()
        mock_arxiv_paper.title = "Paper A"
        mock_arxiv_paper.arxiv_id = "2301.00001"
        mock_arxiv_paper.abstract = "Abstract A"
        mock_arxiv_paper.authors = ["Author 1"]

        mock_s2_paper = MagicMock()
        mock_s2_paper.title = "Paper B"
        mock_s2_paper.arxiv_id = "2301.00002"
        mock_s2_paper.abstract = "Abstract B"
        mock_s2_paper.authors = ["Author 2"]
        mock_s2_paper.citation_count = 50

        with (
            patch("app.graph.nodes.searcher.ArxivClient") as mock_arxiv_cls,
            patch("app.graph.nodes.searcher.SemanticScholarClient") as mock_s2_cls,
        ):
            mock_arxiv = MagicMock()
            mock_arxiv.search_papers = AsyncMock(return_value=[mock_arxiv_paper])
            mock_arxiv.download_pdf = AsyncMock(side_effect=Exception("skip"))
            mock_arxiv_cls.return_value = mock_arxiv

            mock_s2 = MagicMock()
            mock_s2.search_papers = AsyncMock(return_value=[mock_s2_paper])
            mock_s2.close = AsyncMock()
            mock_s2_cls.return_value = mock_s2

            state = AgentState(
                topic="attention",
                sub_questions=["What is attention?"],
            )
            result = await searcher_node(state)

            assert len(result["search_results"]) >= 1

    @pytest.mark.asyncio
    async def test_searcher_handles_api_failures(self) -> None:
        """Searcher should handle API failures gracefully."""
        with (
            patch("app.graph.nodes.searcher.ArxivClient") as mock_arxiv_cls,
            patch("app.graph.nodes.searcher.SemanticScholarClient") as mock_s2_cls,
        ):
            mock_arxiv = MagicMock()
            mock_arxiv.search_papers = AsyncMock(side_effect=Exception("fail"))
            mock_arxiv_cls.return_value = mock_arxiv

            mock_s2 = MagicMock()
            mock_s2.search_papers = AsyncMock(side_effect=Exception("fail"))
            mock_s2.close = AsyncMock()
            mock_s2_cls.return_value = mock_s2

            state = AgentState(topic="test", sub_questions=["Q?"])
            result = await searcher_node(state)

            assert result["search_results"] == []


class TestDeduplication:
    """Tests for paper deduplication."""

    def test_dedup_by_title(self) -> None:
        papers = [
            PaperResult(title="Same Paper", arxiv_id="1", abstract="a", authors=["A"]),
            PaperResult(title="Same Paper", arxiv_id="2", abstract="b", authors=["B"]),
            PaperResult(title="Different Paper", arxiv_id="3", abstract="c", authors=["C"]),
        ]
        result = _deduplicate_papers(papers)
        assert len(result) == 2

    def test_dedup_keeps_higher_citations(self) -> None:
        papers = [
            PaperResult(title="Paper", arxiv_id="1", abstract="a", authors=["A"], citation_count=10),
            PaperResult(title="Paper", arxiv_id="2", abstract="b", authors=["B"], citation_count=100),
        ]
        result = _deduplicate_papers(papers)
        assert len(result) == 1
        assert result[0].citation_count == 100
