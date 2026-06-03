"""PDF ingestion pipeline: extract → chunk → embed → store in ChromaDB.

Handles PDF text extraction via PyMuPDF, chunking, embedding with
sentence-transformers, and upserting into ChromaDB with deduplication.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

import chromadb
import fitz  # PyMuPDF
import structlog
from sentence_transformers import SentenceTransformer

from app.config import Settings, get_settings
from app.metrics import RAG_INGEST_CHUNKS_TOTAL, RAG_INGEST_TOTAL
from app.rag.chunker import RecursiveChunker, TextChunk

logger = structlog.stdlib.get_logger(__name__)


@dataclass
class IngestionStats:
    """Statistics returned after ingesting documents."""

    num_files: int
    num_pages: int
    num_chunks: int
    collection_size: int
    duration_seconds: float
    skipped_chunks: int = 0


@dataclass
class IngestionPipeline:
    """Ingests PDFs into ChromaDB for RAG retrieval.

    Pipeline: PDF → text extraction → chunking → embedding → ChromaDB upsert.

    Features:
      - Per-page text extraction via PyMuPDF.
      - Recursive text chunking with overlap.
      - Embedding via sentence-transformers (CPU-friendly).
      - Deduplication by source+page+chunk_index.
      - Prometheus metrics for ingested documents and chunks.

    Args:
        settings: Application settings. If None, loads from environment.
        collection_name: ChromaDB collection name.
    """

    settings: Settings = field(default_factory=get_settings)
    collection_name: str = "research_papers"
    _chunker: RecursiveChunker = field(init=False, repr=False)
    _embedder: SentenceTransformer = field(init=False, repr=False)
    _collection: chromadb.Collection = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._chunker = RecursiveChunker(chunk_size=512, chunk_overlap=50)

        logger.info("loading_embedding_model", model=self.settings.embedding_model)
        self._embedder = SentenceTransformer(self.settings.embedding_model)

        chroma_client = chromadb.HttpClient(
            host=self.settings.chroma_host,
            port=self.settings.chroma_port,
        )
        self._collection = chroma_client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "ingestion_pipeline_initialized",
            collection=self.collection_name,
            embedding_model=self.settings.embedding_model,
        )

    def ingest_pdf(self, pdf_path: Path) -> IngestionStats:
        """Ingest a single PDF into ChromaDB.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            IngestionStats with ingestion details.

        Raises:
            FileNotFoundError: If the PDF path doesn't exist.
            ValueError: If the file is not a PDF or contains no text.
        """
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        if pdf_path.suffix.lower() != ".pdf":
            raise ValueError(f"Not a PDF file: {pdf_path}")

        start = time.monotonic()
        logger.info("ingest_pdf_start", path=str(pdf_path))

        # 1. Extract text per page.
        pages = self._extract_text(pdf_path)
        if not pages:
            raise ValueError(f"No text extracted from: {pdf_path}")

        # 2. Chunk each page.
        all_chunks: list[TextChunk] = []
        for page_num, page_text in enumerate(pages):
            if not page_text.strip():
                continue
            chunks = self._chunker.split_text(
                page_text,
                source_file=pdf_path.name,
                page_number=page_num,
            )
            all_chunks.extend(chunks)

        if not all_chunks:
            raise ValueError(f"No chunks generated from: {pdf_path}")

        # 3. Deduplicate and upsert.
        new_chunks = self._filter_existing(all_chunks)
        skipped = len(all_chunks) - len(new_chunks)

        if new_chunks:
            self._embed_and_upsert(new_chunks)

        elapsed = time.monotonic() - start
        collection_size = self._collection.count()

        # Record metrics.
        RAG_INGEST_TOTAL.inc()
        RAG_INGEST_CHUNKS_TOTAL.inc(len(new_chunks))

        stats = IngestionStats(
            num_files=1,
            num_pages=len(pages),
            num_chunks=len(new_chunks),
            collection_size=collection_size,
            duration_seconds=round(elapsed, 3),
            skipped_chunks=skipped,
        )
        logger.info(
            "ingest_pdf_complete",
            path=str(pdf_path),
            pages=stats.num_pages,
            chunks=stats.num_chunks,
            skipped=stats.skipped_chunks,
            duration=stats.duration_seconds,
        )
        return stats

    def ingest_directory(self, dir_path: Path) -> IngestionStats:
        """Ingest all PDFs in a directory.

        Args:
            dir_path: Path to directory containing PDF files.

        Returns:
            Aggregated IngestionStats for all files.
        """
        if not dir_path.is_dir():
            raise NotADirectoryError(f"Not a directory: {dir_path}")

        pdf_files = sorted(dir_path.glob("*.pdf"))
        if not pdf_files:
            logger.warning("no_pdfs_found", directory=str(dir_path))
            return IngestionStats(
                num_files=0, num_pages=0, num_chunks=0,
                collection_size=self._collection.count(),
                duration_seconds=0.0,
            )

        start = time.monotonic()
        total_pages = 0
        total_chunks = 0
        total_skipped = 0

        for pdf_path in pdf_files:
            try:
                stats = self.ingest_pdf(pdf_path)
                total_pages += stats.num_pages
                total_chunks += stats.num_chunks
                total_skipped += stats.skipped_chunks
            except Exception as exc:
                logger.error("ingest_file_error", path=str(pdf_path), error=str(exc))
                continue

        return IngestionStats(
            num_files=len(pdf_files),
            num_pages=total_pages,
            num_chunks=total_chunks,
            collection_size=self._collection.count(),
            duration_seconds=round(time.monotonic() - start, 3),
            skipped_chunks=total_skipped,
        )

    # --------------------------------------------------------------------- #
    # Internal helpers
    # --------------------------------------------------------------------- #

    def _extract_text(self, pdf_path: Path) -> list[str]:
        """Extract text from each page of a PDF using PyMuPDF."""
        pages: list[str] = []
        with fitz.open(str(pdf_path)) as doc:
            for page in doc:
                text = page.get_text("text")
                pages.append(text)
        return pages

    def _chunk_id(self, chunk: TextChunk) -> str:
        """Generate a deterministic ID for deduplication."""
        meta = chunk.metadata
        return f"{meta.source_file}::p{meta.page_number}::c{meta.chunk_index}"

    def _filter_existing(self, chunks: list[TextChunk]) -> list[TextChunk]:
        """Filter out chunks that already exist in the collection."""
        if self._collection.count() == 0:
            return chunks

        ids = [self._chunk_id(c) for c in chunks]
        try:
            existing = self._collection.get(ids=ids)
            existing_ids = set(existing["ids"]) if existing["ids"] else set()
        except Exception:
            # If the collection is empty or IDs don't exist, all are new.
            return chunks

        return [c for c, cid in zip(chunks, ids, strict=False) if cid not in existing_ids]

    def _embed_and_upsert(self, chunks: list[TextChunk]) -> None:
        """Embed text chunks and upsert into ChromaDB."""
        texts = [c.text for c in chunks]
        ids = [self._chunk_id(c) for c in chunks]
        metadatas: list[dict[str, str | int | float | bool]] = [
            {
                "source_file": c.metadata.source_file,
                "page_number": c.metadata.page_number,
                "chunk_index": c.metadata.chunk_index,
                "total_chunks": c.metadata.total_chunks,
            }
            for c in chunks
        ]

        # Embed in batches (sentence-transformers handles batching internally).
        embeddings = self._embedder.encode(texts, show_progress_bar=False).tolist()

        # ChromaDB upsert (idempotent).
        batch_size = 100
        for i in range(0, len(chunks), batch_size):
            end = min(i + batch_size, len(chunks))
            self._collection.upsert(
                ids=ids[i:end],
                documents=texts[i:end],
                embeddings=embeddings[i:end],
                metadatas=metadatas[i:end],  # type: ignore[arg-type]
            )

        logger.debug("upserted_chunks", count=len(chunks))
