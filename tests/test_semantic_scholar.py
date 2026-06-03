"""Tests for the Semantic Scholar client — all API calls mocked."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx

from app.tools.semantic_scholar import S2Paper, SemanticScholarClient

_S2_BASE = "https://api.semanticscholar.org/graph/v1"


@pytest.fixture
def mock_settings() -> MagicMock:
    """Create mock settings for S2 client."""
    settings = MagicMock()
    settings.semantic_scholar_api_key = None  # Unauthenticated
    return settings


def _s2_response_data(num_papers: int = 3) -> dict:
    """Generate a mock S2 API search response."""
    papers = []
    for i in range(num_papers):
        papers.append({
            "paperId": f"paper-{i}",
            "title": f"Paper {i}: Attention Mechanisms",
            "abstract": f"Abstract for paper {i}.",
            "year": 2023 - i,
            "citationCount": (num_papers - i) * 100,
            "tldr": {"text": f"TL;DR for paper {i}."},
            "externalIds": {"ArXiv": f"2301.0000{i}"},
            "authors": [{"name": f"Author {i}A"}, {"name": f"Author {i}B"}],
        })
    return {"data": papers, "total": num_papers}


class TestSemanticScholarSearch:
    """Tests for the search_papers method."""

    @pytest.mark.asyncio
    @respx.mock
    async def test_search_returns_papers(self, mock_settings: MagicMock) -> None:
        """Should return a list of S2Paper objects."""
        respx.get(f"{_S2_BASE}/paper/search").mock(
            return_value=httpx.Response(200, json=_s2_response_data(3))
        )

        with patch.object(SemanticScholarClient, "__post_init__"):
            client = SemanticScholarClient(settings=mock_settings)
            client._client = httpx.AsyncClient(base_url=_S2_BASE, timeout=30.0)
            client._last_request_time = 0.0

            papers = await client.search_papers("attention mechanisms")
            await client._client.aclose()

            assert len(papers) == 3
            assert isinstance(papers[0], S2Paper)
            # Should be sorted by citation count descending.
            assert papers[0].citation_count >= papers[1].citation_count
            assert papers[1].citation_count >= papers[2].citation_count

    @pytest.mark.asyncio
    @respx.mock
    async def test_search_empty_results(self, mock_settings: MagicMock) -> None:
        """Should return empty list when no papers match."""
        respx.get(f"{_S2_BASE}/paper/search").mock(
            return_value=httpx.Response(200, json={"data": [], "total": 0})
        )

        with patch.object(SemanticScholarClient, "__post_init__"):
            client = SemanticScholarClient(settings=mock_settings)
            client._client = httpx.AsyncClient(base_url=_S2_BASE, timeout=30.0)
            client._last_request_time = 0.0

            papers = await client.search_papers("nonexistent topic xyz")
            await client._client.aclose()

            assert papers == []

    @pytest.mark.asyncio
    @respx.mock
    async def test_paper_fields_populated(self, mock_settings: MagicMock) -> None:
        """All S2Paper fields should be correctly populated."""
        respx.get(f"{_S2_BASE}/paper/search").mock(
            return_value=httpx.Response(200, json=_s2_response_data(1))
        )

        with patch.object(SemanticScholarClient, "__post_init__"):
            client = SemanticScholarClient(settings=mock_settings)
            client._client = httpx.AsyncClient(base_url=_S2_BASE, timeout=30.0)
            client._last_request_time = 0.0

            papers = await client.search_papers("test")
            await client._client.aclose()

            paper = papers[0]
            assert paper.paper_id == "paper-0"
            assert paper.title == "Paper 0: Attention Mechanisms"
            assert paper.abstract == "Abstract for paper 0."
            assert paper.year == 2023
            assert paper.citation_count == 100
            assert paper.tldr == "TL;DR for paper 0."
            assert paper.arxiv_id == "2301.00000"
            assert len(paper.authors) == 2

    @pytest.mark.asyncio
    @respx.mock
    async def test_handles_missing_fields(self, mock_settings: MagicMock) -> None:
        """Should handle papers with missing optional fields gracefully."""
        data = {
            "data": [{
                "paperId": "p1",
                "title": "Minimal Paper",
                "abstract": None,
                "year": None,
                "citationCount": 0,
                "tldr": None,
                "externalIds": None,
                "authors": None,
            }],
            "total": 1,
        }
        respx.get(f"{_S2_BASE}/paper/search").mock(
            return_value=httpx.Response(200, json=data)
        )

        with patch.object(SemanticScholarClient, "__post_init__"):
            client = SemanticScholarClient(settings=mock_settings)
            client._client = httpx.AsyncClient(base_url=_S2_BASE, timeout=30.0)
            client._last_request_time = 0.0

            papers = await client.search_papers("minimal")
            await client._client.aclose()

            paper = papers[0]
            assert paper.title == "Minimal Paper"
            assert paper.abstract is None
            assert paper.year is None
            assert paper.tldr is None
            assert paper.arxiv_id is None
            assert paper.authors == []
