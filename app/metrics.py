"""Prometheus metrics for the AutoResearch Agent.

Exposes counters, histograms, and gauges for LLM API calls, agent pipeline
execution, and RAG operations.
"""

from __future__ import annotations

from prometheus_client import Counter, Histogram, Summary

# =============================================================================
# LLM API Metrics
# =============================================================================

LLM_REQUEST_TOTAL = Counter(
    "llm_api_request_total",
    "Total LLM API requests",
    ["provider", "model", "status"],
)

LLM_REQUEST_DURATION = Histogram(
    "llm_api_request_duration_seconds",
    "LLM API request latency",
    ["provider", "model"],
    buckets=(0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0),
)

LLM_TOKENS_TOTAL = Counter(
    "llm_api_tokens_total",
    "Total tokens consumed via LLM API",
    ["provider", "model", "type"],  # type label: "prompt" or "completion"
)

# =============================================================================
# Agent Pipeline Metrics
# =============================================================================

AGENT_RESEARCH_TOTAL = Counter(
    "agent_research_total",
    "Total research requests processed",
    ["status"],
)

AGENT_RESEARCH_DURATION = Histogram(
    "agent_research_duration_seconds",
    "End-to-end research pipeline duration",
    buckets=(10, 30, 60, 120, 180, 300, 600),
)

AGENT_ITERATIONS_TOTAL = Counter(
    "agent_iterations_total",
    "Total writer-critic iterations across all research requests",
)

AGENT_NODE_DURATION = Summary(
    "agent_node_duration_seconds",
    "Per-node execution time in the agent graph",
    ["node"],
)

# =============================================================================
# RAG Metrics
# =============================================================================

RAG_INGEST_TOTAL = Counter(
    "rag_ingest_total",
    "Total documents ingested into the vector store",
)

RAG_INGEST_CHUNKS_TOTAL = Counter(
    "rag_ingest_chunks_total",
    "Total chunks ingested into the vector store",
)

RAG_RETRIEVAL_DURATION = Histogram(
    "rag_retrieval_duration_seconds",
    "Hybrid retrieval query latency",
    buckets=(0.1, 0.25, 0.5, 1.0, 2.0, 5.0),
)
