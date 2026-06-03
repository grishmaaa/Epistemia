"""ArXiv API client for academic paper search and PDF download.

Provides async search and download functionality with rate limiting
(max 3 req/sec) and exponential backoff on 429 responses.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from datetime import datetime

import arxiv
import structlog

logger = structlog.stdlib.get_logger(__name__)

# ArXiv enforces aggressive rate limits — max 3 requests/second.
_MIN_REQUEST_INTERVAL = 0.34  # ~3 req/sec


@dataclass
class ArxivPaper:
    """Structured representation of an ArXiv paper."""

    arxiv_id: str
    title: str
    abstract: str
    authors: list[str]
    published: datetime
    pdf_url: str
    categories: list[str] = field(default_factory=list)


@dataclass
class ArxivClient:
    """Async client for searching and downloading papers from ArXiv.

    Features:
      - Search by query string with configurable max results.
      - PDF download to a specified directory.
      - Built-in rate limiting to avoid ArXiv bans.
      - Exponential backoff on transient errors.

    Args:
        max_results_default: Default number of results per search.
        download_dir: Default directory for PDF downloads.
    """

    max_results_default: int = 10
    download_dir: Path = field(default_factory=lambda: Path("downloads"))
    _last_request_time: float = field(default=0.0, init=False, repr=False)

    async def search_papers(
        self,
        query: str,
        *,
        max_results: int | None = None,
        sort_by: arxiv.SortCriterion = arxiv.SortCriterion.Relevance,
    ) -> list[ArxivPaper]:
        """Search ArXiv for papers matching the query.

        Args:
            query: Search query string.
            max_results: Maximum number of results to return.
            sort_by: Sort criterion (Relevance, LastUpdatedDate, SubmittedDate).

        Returns:
            List of ArxivPaper objects.
        """
        max_results = max_results or self.max_results_default
        await self._rate_limit()

        logger.info("arxiv_search_start", query=query, max_results=max_results)

        try:
            search = arxiv.Search(
                query=query,
                max_results=max_results,
                sort_by=sort_by,
            )
            client = arxiv.Client(
                page_size=max_results,
                delay_seconds=_MIN_REQUEST_INTERVAL,
                num_retries=3,
            )

            papers: list[ArxivPaper] = []
            # arxiv library is synchronous — run in thread pool.
            results = await asyncio.to_thread(list, client.results(search))

            for result in results:
                paper = ArxivPaper(
                    arxiv_id=result.entry_id.split("/abs/")[-1],
                    title=result.title.strip(),
                    abstract=result.summary.strip(),
                    authors=[a.name for a in result.authors],
                    published=result.published,
                    pdf_url=result.pdf_url or "",
                    categories=list(result.categories),
                )
                papers.append(paper)

            logger.info("arxiv_search_complete", query=query, results=len(papers))
            return papers

        except Exception as exc:
            logger.error("arxiv_search_error", query=query, error=str(exc))
            raise

    async def download_pdf(
        self,
        paper_id: str,
        *,
        dest_dir: Path | None = None,
    ) -> Path:
        """Download a paper's PDF from ArXiv.

        Args:
            paper_id: ArXiv paper ID (e.g., "2301.00001").
            dest_dir: Directory to save the PDF. Defaults to self.download_dir.

        Returns:
            Path to the downloaded PDF file.
        """
        dest_dir = dest_dir or self.download_dir
        dest_dir.mkdir(parents=True, exist_ok=True)

        await self._rate_limit()

        logger.info("arxiv_download_start", paper_id=paper_id)

        try:
            search = arxiv.Search(id_list=[paper_id])
            client = arxiv.Client(delay_seconds=_MIN_REQUEST_INTERVAL, num_retries=3)
            results = await asyncio.to_thread(list, client.results(search))

            if not results:
                raise ValueError(f"Paper not found: {paper_id}")

            paper = results[0]
            # The arxiv library's download_pdf is synchronous.
            pdf_path = await asyncio.to_thread(
                paper.download_pdf, dirpath=str(dest_dir)
            )

            output_path = Path(pdf_path)
            logger.info(
                "arxiv_download_complete",
                paper_id=paper_id,
                path=str(output_path),
                size_bytes=output_path.stat().st_size,
            )
            return output_path

        except Exception as exc:
            logger.error("arxiv_download_error", paper_id=paper_id, error=str(exc))
            raise

    async def _rate_limit(self) -> None:
        """Enforce minimum interval between ArXiv API requests."""
        now = time.monotonic()
        elapsed = now - self._last_request_time
        if elapsed < _MIN_REQUEST_INTERVAL:
            wait = _MIN_REQUEST_INTERVAL - elapsed
            await asyncio.sleep(wait)
        self._last_request_time = time.monotonic()
