"""Semantic Scholar API client for paper search and metadata retrieval.

Uses the unauthenticated API with a 100 req / 5 min rate limit.
Includes automatic rate limiting and exponential backoff.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
import structlog

from app.config import Settings, get_settings

logger = structlog.stdlib.get_logger(__name__)

_S2_BASE_URL = "https://api.semanticscholar.org/graph/v1"
_S2_FIELDS = "title,abstract,year,citationCount,tldr,externalIds,authors"

# Unauthenticated: 100 requests per 5 minutes ≈ 1 request per 3 seconds.
_UNAUTHENTICATED_INTERVAL = 3.0
# Authenticated: 1 request per second.
_AUTHENTICATED_INTERVAL = 1.0


@dataclass
class S2Paper:
    """Structured representation of a Semantic Scholar paper."""

    paper_id: str
    title: str
    abstract: str | None
    year: int | None
    citation_count: int
    tldr: str | None
    arxiv_id: str | None
    authors: list[str] = field(default_factory=list)


@dataclass
class SemanticScholarClient:
    """Async client for the Semantic Scholar Academic Graph API.

    Features:
      - Paper search with configurable field selection.
      - Automatic rate limiting (3s unauthenticated, 1s authenticated).
      - Exponential backoff on 429 Too Many Requests.

    Args:
        settings: Application settings. If None, loads from environment.
        max_retries: Maximum retry attempts on transient errors.
    """

    settings: Settings = field(default_factory=get_settings)
    max_retries: int = 3
    _last_request_time: float = field(default=0.0, init=False, repr=False)
    _client: httpx.AsyncClient = field(init=False, repr=False)

    def __post_init__(self) -> None:
        headers: dict[str, str] = {"Accept": "application/json"}
        api_key = self.settings.semantic_scholar_api_key
        if api_key:
            headers["x-api-key"] = api_key
            logger.info("s2_client_initialized", authenticated=True)
        else:
            logger.info("s2_client_initialized", authenticated=False)

        self._client = httpx.AsyncClient(
            base_url=_S2_BASE_URL,
            headers=headers,
            timeout=30.0,
        )

    @property
    def _min_interval(self) -> float:
        """Minimum interval between requests based on auth status."""
        if self.settings.semantic_scholar_api_key:
            return _AUTHENTICATED_INTERVAL
        return _UNAUTHENTICATED_INTERVAL

    async def search_papers(
        self,
        query: str,
        *,
        limit: int = 10,
    ) -> list[S2Paper]:
        """Search Semantic Scholar for papers matching the query.

        Args:
            query: Search query string.
            limit: Maximum number of results (1-100).

        Returns:
            List of S2Paper objects, sorted by citation count descending.
        """
        await self._rate_limit()

        logger.info("s2_search_start", query=query, limit=limit)

        params: dict[str, str | int] = {
            "query": query,
            "limit": min(limit, 100),
            "fields": _S2_FIELDS,
        }

        data = await self._request_with_retry("GET", "/paper/search", params=params)

        papers: list[S2Paper] = []
        raw_data = data.get("data", [])
        items: list[Any] = raw_data if isinstance(raw_data, list) else []
        for item in items:
            ext_ids: dict[str, Any] = item.get("externalIds") or {}
            tldr_obj: Any = item.get("tldr")
            auth_list: list[Any] = item.get("authors") or []

            paper = S2Paper(
                paper_id=str(item.get("paperId", "")),
                title=str(item.get("title", "")),
                abstract=item.get("abstract"),
                year=item.get("year"),
                citation_count=int(item.get("citationCount", 0)),
                tldr=tldr_obj.get("text") if isinstance(tldr_obj, dict) else None,
                arxiv_id=ext_ids.get("ArXiv") if isinstance(ext_ids, dict) else None,
                authors=[str(a.get("name", "")) for a in auth_list if isinstance(a, dict)],
            )
            papers.append(paper)

        # Sort by citation count descending.
        papers.sort(key=lambda p: p.citation_count, reverse=True)

        logger.info("s2_search_complete", query=query, results=len(papers))
        return papers

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.aclose()

    # --------------------------------------------------------------------- #
    # Internal helpers
    # --------------------------------------------------------------------- #

    async def _request_with_retry(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str | int] | None = None,
    ) -> dict[str, object]:
        """Make an API request with exponential backoff on 429s."""
        backoff_delays = [2.0, 5.0, 10.0]
        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                response = await self._client.request(method, path, params=params)

                if response.status_code == 429:
                    if attempt < self.max_retries:
                        delay = backoff_delays[attempt - 1]
                        logger.warning(
                            "s2_rate_limited",
                            attempt=attempt,
                            retry_in=delay,
                        )
                        await asyncio.sleep(delay)
                        continue
                    raise httpx.HTTPStatusError(
                        "Rate limited",
                        request=response.request,
                        response=response,
                    )

                response.raise_for_status()
                return response.json()  # type: ignore[no-any-return]

            except httpx.HTTPStatusError as exc:
                last_error = exc
                if exc.response.status_code != 429:
                    logger.error(
                        "s2_request_error",
                        status=exc.response.status_code,
                        error=str(exc),
                    )
                    raise
            except httpx.RequestError as exc:
                last_error = exc
                if attempt < self.max_retries:
                    delay = backoff_delays[attempt - 1]
                    logger.warning(
                        "s2_request_retry",
                        attempt=attempt,
                        error=str(exc),
                        retry_in=delay,
                    )
                    await asyncio.sleep(delay)
                else:
                    logger.error("s2_request_failed", attempts=self.max_retries, error=str(exc))
                    raise

        raise RuntimeError(f"S2 API failed after {self.max_retries} retries: {last_error}")

    async def _rate_limit(self) -> None:
        """Enforce minimum interval between Semantic Scholar API requests."""
        now = time.monotonic()
        elapsed = now - self._last_request_time
        if elapsed < self._min_interval:
            wait = self._min_interval - elapsed
            await asyncio.sleep(wait)
        self._last_request_time = time.monotonic()
