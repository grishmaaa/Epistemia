"""Tests for the ArXiv client — all API calls mocked."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest

from app.tools.arxiv_client import ArxivClient, ArxivPaper

if TYPE_CHECKING:
    from pathlib import Path


def _make_mock_result(
    entry_id: str = "http://arxiv.org/abs/2301.00001",
    title: str = "Test Paper on Attention",
    summary: str = "This paper explores attention mechanisms.",
    authors: list[str] | None = None,
    pdf_url: str = "http://arxiv.org/pdf/2301.00001",
) -> MagicMock:
    """Create a mock arxiv.Result object."""
    result = MagicMock()
    result.entry_id = entry_id
    result.title = title
    result.summary = summary
    result.authors = [MagicMock(name=a) for a in (authors or ["Author A", "Author B"])]
    # Fix: MagicMock(name=...) uses name as the mock's name, not the attribute.
    for mock_author, name in zip(result.authors, authors or ["Author A", "Author B"], strict=False):
        mock_author.name = name
    result.published = datetime(2023, 1, 1, tzinfo=timezone.utc)  # noqa: UP017
    result.pdf_url = pdf_url
    result.categories = ["cs.CL", "cs.AI"]
    return result


class TestArxivClientSearch:
    """Tests for the search_papers method."""

    @pytest.mark.asyncio
    async def test_search_returns_papers(self) -> None:
        """Should return a list of ArxivPaper objects."""
        mock_results = [
            _make_mock_result(entry_id="http://arxiv.org/abs/2301.00001", title="Paper 1"),
            _make_mock_result(entry_id="http://arxiv.org/abs/2301.00002", title="Paper 2"),
        ]

        with patch("app.tools.arxiv_client.arxiv") as mock_arxiv:
            mock_client_instance = MagicMock()
            mock_client_instance.results.return_value = iter(mock_results)
            mock_arxiv.Client.return_value = mock_client_instance
            mock_arxiv.Search.return_value = MagicMock()
            mock_arxiv.SortCriterion.Relevance = "relevance"

            client = ArxivClient(max_results_default=10)
            papers = await client.search_papers("attention mechanisms")

            assert len(papers) == 2
            assert isinstance(papers[0], ArxivPaper)
            assert papers[0].title == "Paper 1"
            assert papers[1].title == "Paper 2"

    @pytest.mark.asyncio
    async def test_search_empty_results(self) -> None:
        """Should return an empty list when no papers match."""
        with patch("app.tools.arxiv_client.arxiv") as mock_arxiv:
            mock_client_instance = MagicMock()
            mock_client_instance.results.return_value = iter([])
            mock_arxiv.Client.return_value = mock_client_instance
            mock_arxiv.Search.return_value = MagicMock()
            mock_arxiv.SortCriterion.Relevance = "relevance"

            client = ArxivClient()
            papers = await client.search_papers("nonexistent topic xyz123")
            assert papers == []

    @pytest.mark.asyncio
    async def test_paper_fields_populated(self) -> None:
        """All ArxivPaper fields should be correctly populated."""
        mock_result = _make_mock_result(
            title="  Spaces Around Title  ",
            summary="  Summary with spaces  ",
        )

        with patch("app.tools.arxiv_client.arxiv") as mock_arxiv:
            mock_client_instance = MagicMock()
            mock_client_instance.results.return_value = iter([mock_result])
            mock_arxiv.Client.return_value = mock_client_instance
            mock_arxiv.Search.return_value = MagicMock()
            mock_arxiv.SortCriterion.Relevance = "relevance"

            client = ArxivClient()
            papers = await client.search_papers("test")

            paper = papers[0]
            assert paper.title == "Spaces Around Title"  # Stripped
            assert paper.abstract == "Summary with spaces"  # Stripped
            assert paper.arxiv_id == "2301.00001"
            assert len(paper.authors) == 2
            assert paper.categories == ["cs.CL", "cs.AI"]


class TestArxivClientDownload:
    """Tests for the download_pdf method."""

    @pytest.mark.asyncio
    async def test_download_creates_file(self, tmp_path: Path) -> None:
        """Should download a PDF and return its path."""
        expected_path = tmp_path / "2301.00001v1.Attention_Mechanism.pdf"
        expected_path.write_bytes(b"%PDF-1.4 test content")

        mock_result = MagicMock()
        mock_result.download_pdf.return_value = str(expected_path)

        with patch("app.tools.arxiv_client.arxiv") as mock_arxiv:
            mock_client_instance = MagicMock()
            mock_client_instance.results.return_value = iter([mock_result])
            mock_arxiv.Client.return_value = mock_client_instance
            mock_arxiv.Search.return_value = MagicMock()

            client = ArxivClient(download_dir=tmp_path)
            path = await client.download_pdf("2301.00001", dest_dir=tmp_path)

            assert path.exists()
            assert path.suffix == ".pdf"

    @pytest.mark.asyncio
    async def test_download_paper_not_found(self, tmp_path: Path) -> None:
        """Should raise ValueError when paper ID doesn't exist."""
        with patch("app.tools.arxiv_client.arxiv") as mock_arxiv:
            mock_client_instance = MagicMock()
            mock_client_instance.results.return_value = iter([])
            mock_arxiv.Client.return_value = mock_client_instance
            mock_arxiv.Search.return_value = MagicMock()

            client = ArxivClient(download_dir=tmp_path)
            with pytest.raises(ValueError, match="Paper not found"):
                await client.download_pdf("9999.99999", dest_dir=tmp_path)
