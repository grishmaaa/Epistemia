"""Hybrid retriever: dense (ChromaDB) + sparse (BM25) + reranking.

Three-stage pipeline:
  1. Dense retrieval via ChromaDB embedding similarity (top-50)
  2. Sparse retrieval via BM25 over raw text (top-50)
  3. Reciprocal Rank Fusion (k=60) + cross-encoder reranking → top-10
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import chromadb
import structlog
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from app.config import Settings, get_settings
from app.metrics import RAG_RETRIEVAL_DURATION

logger = structlog.stdlib.get_logger(__name__)


@dataclass
class RetrievedChunk:
    """A retrieved text chunk with relevance metadata."""

    text: str
    source: str
    page_number: int
    score: float
    chunk_index: int = 0


@dataclass
class HybridRetriever:
    """Hybrid retrieval combining dense, sparse, and reranking stages.

    Pipeline:
      1. Dense: ChromaDB cosine similarity search → top-N candidates.
      2. Sparse: BM25 keyword matching → top-N candidates.
      3. Fusion: Reciprocal Rank Fusion merges both result sets.
      4. Rerank: Cross-encoder scores fused candidates → top-K final results.

    Args:
        settings: Application settings. If None, loads from environment.
        collection_name: ChromaDB collection to query.
        dense_top_n: Number of dense retrieval candidates.
        sparse_top_n: Number of sparse retrieval candidates.
        rrf_k: RRF constant (higher = less aggressive rank decay).
        rerank_model: Cross-encoder model for reranking.
        final_top_k: Number of final results to return.
    """

    settings: Settings = field(default_factory=get_settings)
    collection_name: str = "research_papers"
    dense_top_n: int = 50
    sparse_top_n: int = 50
    rrf_k: int = 60
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    final_top_k: int = 10
    _embedder: SentenceTransformer = field(init=False, repr=False)
    _cross_encoder: CrossEncoder = field(init=False, repr=False)
    _collection: chromadb.Collection = field(init=False, repr=False)

    def __post_init__(self) -> None:
        logger.info("loading_retriever_models", embedding=self.settings.embedding_model, reranker=self.rerank_model)

        self._embedder = SentenceTransformer(self.settings.embedding_model)
        self._cross_encoder = CrossEncoder(self.rerank_model)

        chroma_client = chromadb.HttpClient(
            host=self.settings.chroma_host,
            port=self.settings.chroma_port,
        )
        self._collection = chroma_client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("retriever_initialized", collection=self.collection_name)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Run the full hybrid retrieval pipeline.

        Args:
            query: The search query.
            top_k: Number of results to return. Defaults to self.final_top_k.

        Returns:
            List of RetrievedChunk objects sorted by relevance score.
        """
        top_k = top_k or self.final_top_k
        start = time.monotonic()

        logger.info("retrieval_start", query=query[:80], top_k=top_k)

        # Stage 1: Dense retrieval.
        dense_results = self._dense_search(query)

        # Stage 2: Sparse retrieval (BM25).
        sparse_results = self._sparse_search(query)

        # Stage 3: Reciprocal Rank Fusion.
        fused = self._reciprocal_rank_fusion(dense_results, sparse_results)

        # Stage 4: Cross-encoder reranking.
        reranked = self._rerank(query, fused, top_k=top_k) if fused else []

        elapsed = time.monotonic() - start
        RAG_RETRIEVAL_DURATION.observe(elapsed)

        logger.info(
            "retrieval_complete",
            query=query[:80],
            dense=len(dense_results),
            sparse=len(sparse_results),
            fused=len(fused),
            final=len(reranked),
            duration=round(elapsed, 3),
        )
        return reranked

    # --------------------------------------------------------------------- #
    # Stage 1: Dense retrieval
    # --------------------------------------------------------------------- #

    def _dense_search(self, query: str) -> list[RetrievedChunk]:
        """Retrieve top-N chunks via ChromaDB embedding similarity."""
        if self._collection.count() == 0:
            return []

        n_results = min(self.dense_top_n, self._collection.count())
        query_embedding: list[float] = self._embedder.encode(query).tolist()

        results = self._collection.query(
            query_embeddings=[query_embedding],  # type: ignore[arg-type]
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        chunks: list[RetrievedChunk] = []
        documents: list[Any] = (results.get("documents") or [[]])[0]
        metadatas: list[Any] = (results.get("metadatas") or [[]])[0]
        distances: list[float] = (results.get("distances") or [[]])[0]

        for doc, meta, dist in zip(documents, metadatas, distances, strict=False):
            if doc is None or meta is None:
                continue
            # ChromaDB cosine distance: 0 = identical, 2 = opposite.
            # Convert to similarity score: 1 - (distance / 2).
            score = 1.0 - (dist / 2.0)
            chunks.append(RetrievedChunk(
                text=doc,
                source=meta.get("source_file", ""),
                page_number=meta.get("page_number", 0),
                score=score,
                chunk_index=meta.get("chunk_index", 0),
            ))

        return chunks

    # --------------------------------------------------------------------- #
    # Stage 2: Sparse retrieval (BM25)
    # --------------------------------------------------------------------- #

    def _sparse_search(self, query: str) -> list[RetrievedChunk]:
        """Retrieve top-N chunks via BM25 keyword matching."""
        if self._collection.count() == 0:
            return []

        # Pull all documents from the collection for BM25.
        all_docs = self._collection.get(include=["documents", "metadatas"])
        documents = all_docs.get("documents", [])
        metadatas = all_docs.get("metadatas", [])

        if not documents:
            return []

        # Tokenize for BM25.
        tokenized_corpus = [doc.lower().split() for doc in documents if doc]
        if not tokenized_corpus:
            return []

        bm25 = BM25Okapi(tokenized_corpus)
        query_tokens = query.lower().split()
        scores = bm25.get_scores(query_tokens)

        # Get top-N indices.
        n = min(self.sparse_top_n, len(scores))
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]

        chunks: list[RetrievedChunk] = []
        for idx in top_indices:
            if scores[idx] <= 0:
                continue
            meta: dict[str, Any] = metadatas[idx] if metadatas and idx < len(metadatas) else {}  # type: ignore[assignment]
            chunks.append(RetrievedChunk(
                text=documents[idx] or "",
                source=str(meta.get("source_file", "")) if meta else "",
                page_number=int(meta.get("page_number", 0)) if meta else 0,
                score=float(scores[idx]),
                chunk_index=int(meta.get("chunk_index", 0)) if meta else 0,
            ))

        return chunks

    # --------------------------------------------------------------------- #
    # Stage 3: Reciprocal Rank Fusion
    # --------------------------------------------------------------------- #

    def _reciprocal_rank_fusion(
        self,
        *result_lists: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        """Merge multiple ranked result lists using Reciprocal Rank Fusion.

        RRF score = sum(1 / (k + rank_i)) across all lists where the document appears.
        """
        # Use (source, page_number, chunk_index) as a unique document key.
        rrf_scores: dict[tuple[str, int, int], float] = {}
        chunk_map: dict[tuple[str, int, int], RetrievedChunk] = {}

        for results in result_lists:
            for rank, chunk in enumerate(results):
                key = (chunk.source, chunk.page_number, chunk.chunk_index)
                rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (self.rrf_k + rank + 1)
                if key not in chunk_map:
                    chunk_map[key] = chunk

        # Sort by RRF score descending.
        sorted_keys = sorted(rrf_scores.keys(), key=lambda k: rrf_scores[k], reverse=True)

        fused: list[RetrievedChunk] = []
        for key in sorted_keys:
            chunk = chunk_map[key]
            chunk.score = rrf_scores[key]  # Replace original score with RRF score.
            fused.append(chunk)

        return fused

    # --------------------------------------------------------------------- #
    # Stage 4: Cross-encoder reranking
    # --------------------------------------------------------------------- #

    def _rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_k: int = 10,
    ) -> list[RetrievedChunk]:
        """Rerank chunks using a cross-encoder model."""
        if not chunks:
            return []

        # Prepare (query, document) pairs for the cross-encoder.
        pairs: list[tuple[str, str]] = [(query, chunk.text) for chunk in chunks]
        scores: Any = self._cross_encoder.predict(pairs)  # type: ignore[arg-type]

        # Assign cross-encoder scores and sort.
        for chunk, score in zip(chunks, scores, strict=False):
            chunk.score = float(score)

        reranked = sorted(chunks, key=lambda c: c.score, reverse=True)
        return reranked[:top_k]
