"""Searcher node: queries ArXiv and Semantic Scholar for relevant papers.

Fires parallel searches across both APIs, deduplicates results,
and downloads top PDFs for RAG ingestion.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import structlog

from app.graph.state import AgentState, PaperResult
from app.metrics import AGENT_NODE_DURATION
from app.tools.arxiv_client import ArxivClient
from app.tools.semantic_scholar import SemanticScholarClient

logger = structlog.stdlib.get_logger(__name__)

_MAX_PDFS_TO_DOWNLOAD = 5


async def searcher_node(state: AgentState) -> AgentState:
    """Search ArXiv and Semantic Scholar for papers matching sub-questions.

    Args:
        state: Current agent state with 'sub_questions' populated.

    Returns:
        Updated state with 'search_results' populated.
    """
    start = time.monotonic()
    sub_questions = state.get("sub_questions", [])
    topic = state.get("topic", "")
    logger.info("searcher_start", topic=topic, num_questions=len(sub_questions))

    arxiv_client = ArxivClient(max_results_default=5)
    s2_client = SemanticScholarClient()

    all_papers: list[PaperResult] = []

    try:
        # Build search queries from sub-questions.
        queries = sub_questions[:3] if sub_questions else [topic]

        for query in queries:
            try:
                # Parallel search across both APIs.
                arxiv_task = arxiv_client.search_papers(query, max_results=5)
                s2_task = s2_client.search_papers(query, limit=5)

                results = await asyncio.gather(
                    arxiv_task, s2_task, return_exceptions=True
                )
                arxiv_results = results[0]
                s2_results = results[1]

                # Process ArXiv results.
                if not isinstance(arxiv_results, BaseException):
                    for arxiv_paper in arxiv_results:
                        all_papers.append(PaperResult(
                            title=arxiv_paper.title,
                            arxiv_id=arxiv_paper.arxiv_id,
                            abstract=arxiv_paper.abstract,
                            authors=arxiv_paper.authors,
                            source="arxiv",
                            pdf_path=None,
                        ))
                else:
                    logger.warning("arxiv_search_failed", query=query, error=str(arxiv_results))

                # Process S2 results.
                if not isinstance(s2_results, BaseException):
                    for s2_paper in s2_results:
                        all_papers.append(PaperResult(
                            title=s2_paper.title,
                            arxiv_id=s2_paper.arxiv_id,
                            abstract=s2_paper.abstract or "",
                            authors=s2_paper.authors,
                            citation_count=s2_paper.citation_count,
                            source="s2",
                        ))
                else:
                    logger.warning("s2_search_failed", query=query, error=str(s2_results))

            except Exception as exc:
                logger.warning("search_query_error", query=query, error=str(exc))
                continue

        # Deduplicate by normalized title.
        deduped = _deduplicate_papers(all_papers)

        # Download top PDFs.
        papers_with_pdfs = await _download_top_pdfs(deduped, arxiv_client)

        elapsed = time.monotonic() - start
        AGENT_NODE_DURATION.labels(node="searcher").observe(elapsed)

        logger.info(
            "searcher_complete",
            total_found=len(all_papers),
            deduped=len(deduped),
            with_pdfs=sum(1 for p in papers_with_pdfs if p.pdf_path),
            duration=round(elapsed, 3),
        )

        return AgentState(
            topic=topic,
            sub_questions=sub_questions,
            search_results=papers_with_pdfs,
            error_count=state.get("error_count", 0),
            last_error=None,
        )

    except Exception as exc:
        logger.error("searcher_error", error=str(exc))
        elapsed = time.monotonic() - start
        AGENT_NODE_DURATION.labels(node="searcher").observe(elapsed)

        return AgentState(
            topic=topic,
            sub_questions=sub_questions,
            search_results=[],
            error_count=state.get("error_count", 0) + 1,
            last_error=str(exc),
        )

    finally:
        await s2_client.close()


def _deduplicate_papers(papers: list[PaperResult]) -> list[PaperResult]:
    """Deduplicate papers by normalized title."""
    seen: dict[str, PaperResult] = {}
    for paper in papers:
        key = paper.title.lower().strip()
        if key not in seen:
            seen[key] = paper
        elif paper.citation_count > seen[key].citation_count:
            # Keep the version with more metadata.
            seen[key] = paper
    return list(seen.values())


async def _download_top_pdfs(
    papers: list[PaperResult],
    arxiv_client: ArxivClient,
) -> list[PaperResult]:
    """Download PDFs for papers that have ArXiv IDs."""
    download_dir = Path("downloads")
    download_dir.mkdir(exist_ok=True)

    # Prioritize papers with ArXiv IDs, sort by citation count.
    downloadable = [p for p in papers if p.arxiv_id]
    downloadable.sort(key=lambda p: p.citation_count, reverse=True)

    downloaded = 0
    for paper in downloadable[:_MAX_PDFS_TO_DOWNLOAD]:
        try:
            pdf_path = await arxiv_client.download_pdf(
                paper.arxiv_id or "",  # Already filtered above.
                dest_dir=download_dir,
            )
            paper.pdf_path = str(pdf_path)
            downloaded += 1
            logger.debug("pdf_downloaded", title=paper.title[:60], path=str(pdf_path))
        except Exception as exc:
            logger.warning(
                "pdf_download_failed",
                title=paper.title[:60],
                arxiv_id=paper.arxiv_id,
                error=str(exc),
            )

    logger.info("pdfs_downloaded", count=downloaded, total_attempted=min(len(downloadable), _MAX_PDFS_TO_DOWNLOAD))
    return papers
