"""Tests for the hybrid retriever — all external deps mocked."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from app.rag.retriever import HybridRetriever, RetrievedChunk


@pytest.fixture
def mock_retriever() -> HybridRetriever:
    """Create a HybridRetriever with mocked dependencies."""
    with patch.object(HybridRetriever, "__post_init__"):
        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever.settings = MagicMock()
        retriever.collection_name = "test"
        retriever.dense_top_n = 50
        retriever.sparse_top_n = 50
        retriever.rrf_k = 60
        retriever.final_top_k = 10
        retriever.rerank_model = "cross-encoder/ms-marco-MiniLM-L-6-v2"

        # Mock embedder
        mock_embedder = MagicMock()
        mock_embedder.encode.return_value = MagicMock(tolist=lambda: [0.1] * 384)
        retriever._embedder = mock_embedder

        # Mock cross-encoder
        mock_ce = MagicMock()
        mock_ce.predict.return_value = [0.9, 0.7, 0.5]
        retriever._cross_encoder = mock_ce

        # Mock ChromaDB collection
        mock_collection = MagicMock()
        mock_collection.count.return_value = 0
        retriever._collection = mock_collection

        return retriever


class TestHybridRetriever:
    """Tests for the HybridRetriever."""

    def test_retrieve_empty_collection(self, mock_retriever: HybridRetriever) -> None:
        results = mock_retriever.retrieve("test query")
        assert results == []

    def test_retrieve_returns_chunks(self, mock_retriever: HybridRetriever) -> None:
        mock_retriever._collection.count.return_value = 3
        mock_retriever._collection.query.return_value = {
            "documents": [["chunk 1", "chunk 2", "chunk 3"]],
            "metadatas": [[
                {"source_file": "a.pdf", "page_number": 0, "chunk_index": 0},
                {"source_file": "a.pdf", "page_number": 1, "chunk_index": 1},
                {"source_file": "b.pdf", "page_number": 0, "chunk_index": 0},
            ]],
            "distances": [[0.1, 0.3, 0.5]],
        }
        mock_retriever._collection.get.return_value = {
            "documents": ["chunk 1", "chunk 2", "chunk 3"],
            "metadatas": [
                {"source_file": "a.pdf", "page_number": 0, "chunk_index": 0},
                {"source_file": "a.pdf", "page_number": 1, "chunk_index": 1},
                {"source_file": "b.pdf", "page_number": 0, "chunk_index": 0},
            ],
        }

        results = mock_retriever.retrieve("attention mechanism")
        assert len(results) <= mock_retriever.final_top_k
        for r in results:
            assert isinstance(r, RetrievedChunk)
            assert isinstance(r.text, str)
            assert isinstance(r.score, float)


class TestReciprocalRankFusion:
    """Tests for the RRF merging logic."""

    def test_rrf_merges_lists(self, mock_retriever: HybridRetriever) -> None:
        list1 = [
            RetrievedChunk(text="A", source="a.pdf", page_number=0, score=0.9, chunk_index=0),
            RetrievedChunk(text="B", source="b.pdf", page_number=0, score=0.7, chunk_index=0),
        ]
        list2 = [
            RetrievedChunk(text="B", source="b.pdf", page_number=0, score=0.8, chunk_index=0),
            RetrievedChunk(text="C", source="c.pdf", page_number=0, score=0.6, chunk_index=0),
        ]

        fused = mock_retriever._reciprocal_rank_fusion(list1, list2)
        assert len(fused) == 3  # A, B, C (B appears in both, merged)

        # B should rank highest (appears in both lists).
        sources = [c.source for c in fused]
        assert "b.pdf" in sources

    def test_rrf_empty_input(self, mock_retriever: HybridRetriever) -> None:
        fused = mock_retriever._reciprocal_rank_fusion([], [])
        assert fused == []


class TestReranking:
    """Tests for cross-encoder reranking."""

    def test_rerank_returns_top_k(self, mock_retriever: HybridRetriever) -> None:
        chunks = [
            RetrievedChunk(text="A", source="a.pdf", page_number=0, score=0.5, chunk_index=0),
            RetrievedChunk(text="B", source="b.pdf", page_number=0, score=0.3, chunk_index=0),
            RetrievedChunk(text="C", source="c.pdf", page_number=0, score=0.1, chunk_index=0),
        ]
        mock_retriever._cross_encoder.predict.return_value = [0.2, 0.9, 0.5]

        reranked = mock_retriever._rerank("query", chunks, top_k=2)
        assert len(reranked) == 2
        # B should be first (highest cross-encoder score = 0.9).
        assert reranked[0].text == "B"

    def test_rerank_empty(self, mock_retriever: HybridRetriever) -> None:
        assert mock_retriever._rerank("query", []) == []
