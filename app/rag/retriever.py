"""Hybrid retriever: dense (ChromaDB) + sparse (BM25) + reranking.

Three-stage pipeline:
  1. Dense retrieval via ChromaDB embedding similarity (top-50)
  2. Sparse retrieval via BM25 over raw text (top-50)
  3. Reciprocal Rank Fusion (k=60) + cross-encoder reranking → top-10

NOTE: Stub — full implementation in Phase 2.
"""
