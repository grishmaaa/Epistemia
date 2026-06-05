"""Retriever node: ingests PDFs and runs hybrid retrieval.

Takes downloaded PDFs from the searcher, ingests them into ChromaDB,
then runs hybrid retrieval for each sub-question.
"""

from __future__ import annotations

import time
from pathlib import Path

import structlog

from app.config import get_settings
from app.graph.state import AgentState
from app.metrics import AGENT_NODE_DURATION
from app.rag.ingest import IngestionPipeline
from app.rag.retriever import HybridRetriever

logger = structlog.stdlib.get_logger(__name__)


async def retriever_node(state: AgentState) -> AgentState:
    """Ingest PDFs and retrieve relevant chunks for each sub-question.

    Args:
        state: Current agent state with 'search_results' and 'sub_questions'.

    Returns:
        Updated state with 'retrieved_chunks' populated.
    """
    start = time.monotonic()
    search_results = state.get("search_results", [])
    sub_questions = state.get("sub_questions", [])
    topic = state.get("topic", "")

    logger.info(
        "retriever_start",
        num_papers=len(search_results),
        num_questions=len(sub_questions),
    )

    settings = get_settings()
    all_chunks: list[dict[str, str]] = []

    try:
        # 1. Ingest PDFs that have been downloaded.
        pdf_paths = [
            Path(p.pdf_path)
            for p in search_results
            if p.pdf_path and Path(p.pdf_path).exists()
        ]

        if pdf_paths:
            pipeline = IngestionPipeline(settings=settings)
            for pdf_path in pdf_paths:
                try:
                    stats = pipeline.ingest_pdf(pdf_path)
                    logger.info(
                        "pdf_ingested",
                        path=str(pdf_path),
                        chunks=stats.num_chunks,
                    )
                except Exception as exc:
                    logger.warning("ingest_error", path=str(pdf_path), error=str(exc))
        else:
            logger.warning("no_pdfs_to_ingest")

        # 2. Retrieve chunks for each sub-question.
        retriever = HybridRetriever(settings=settings, final_top_k=5)

        for question in sub_questions:
            try:
                chunks = retriever.retrieve(question, top_k=5)
                for chunk in chunks:
                    all_chunks.append({
                        "text": chunk.text,
                        "source": chunk.source,
                        "page": str(chunk.page_number),
                        "score": f"{chunk.score:.3f}",
                        "question": question,
                    })
            except Exception as exc:
                logger.warning("retrieval_error", question=question[:60], error=str(exc))

        # Deduplicate chunks by text content.
        seen_texts: set[str] = set()
        deduped_chunks: list[dict[str, str]] = []
        for chunk in all_chunks:
            text_key = chunk["text"][:100]  # Use first 100 chars as key.
            if text_key not in seen_texts:
                seen_texts.add(text_key)
                deduped_chunks.append(chunk)

        elapsed = time.monotonic() - start
        AGENT_NODE_DURATION.labels(node="retriever").observe(elapsed)

        logger.info(
            "retriever_complete",
            total_chunks=len(all_chunks),
            deduped_chunks=len(deduped_chunks),
            duration=round(elapsed, 3),
        )

        return AgentState(
            topic=topic,
            sub_questions=sub_questions,
            search_results=search_results,
            retrieved_chunks=deduped_chunks,
            iteration=state.get("iteration", 0),
            error_count=state.get("error_count", 0),
            last_error=None,
        )

    except Exception as exc:
        logger.error("retriever_error", error=str(exc))
        elapsed = time.monotonic() - start
        AGENT_NODE_DURATION.labels(node="retriever").observe(elapsed)

        return AgentState(
            topic=topic,
            sub_questions=sub_questions,
            search_results=search_results,
            retrieved_chunks=[],
            iteration=state.get("iteration", 0),
            error_count=state.get("error_count", 0) + 1,
            last_error=str(exc),
        )
