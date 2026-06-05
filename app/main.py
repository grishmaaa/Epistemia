"""FastAPI application entrypoint for the AutoResearch Agent.

Provides:
  POST /research  — Submit a research topic, get a cited markdown report.
  GET  /health    — Liveness / readiness check.
  GET  /metrics   — Prometheus metrics exposition.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import structlog
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from prometheus_client import generate_latest
from pydantic import BaseModel, Field

from app.config import get_settings
from app.graph.builder import compile_graph
from app.graph.state import AgentState
from app.logging_config import setup_logging
from app.metrics import AGENT_RESEARCH_DURATION, AGENT_RESEARCH_TOTAL

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

logger = structlog.stdlib.get_logger(__name__)

# Compiled graph — initialized at startup.
_compiled_graph: object | None = None


# =============================================================================
# Request / Response Schemas
# =============================================================================


class ResearchRequest(BaseModel):
    """Request body for the /research endpoint."""

    topic: str = Field(
        ...,
        min_length=3,
        max_length=500,
        description="Research topic to investigate.",
        examples=["Recent advances in efficient attention mechanisms"],
    )


class ResearchResponse(BaseModel):
    """Response body for the /research endpoint."""

    topic: str
    report: str
    iterations: int
    duration_seconds: float


class HealthResponse(BaseModel):
    """Response body for the /health endpoint."""

    status: str
    service: str
    version: str


# =============================================================================
# Application Lifespan
# =============================================================================


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Application startup and shutdown lifecycle."""
    global _compiled_graph
    settings = get_settings()
    setup_logging(log_level=settings.log_level, log_format=settings.log_format)
    logger.info(
        "autoresearch_agent_starting",
        provider=settings.llm_api_provider,
        model=settings.llm_model_name,
    )

    # Compile the agent graph at startup.
    _compiled_graph = compile_graph()
    logger.info("agent_graph_ready")

    yield
    logger.info("autoresearch_agent_shutdown")


# =============================================================================
# FastAPI App
# =============================================================================

app = FastAPI(
    title="AutoResearch Agent",
    description="Multi-agent research pipeline: topic → cited markdown report.",
    version="0.1.0",
    lifespan=lifespan,
)


# =============================================================================
# Endpoints
# =============================================================================


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Liveness and readiness check."""
    return HealthResponse(
        status="ok",
        service="autoresearch-agent",
        version="0.1.0",
    )


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics() -> str:
    """Prometheus metrics exposition endpoint."""
    return generate_latest().decode("utf-8")


@app.post("/research", response_model=ResearchResponse)
async def research(request: ResearchRequest) -> ResearchResponse:
    """Submit a research topic and receive a cited markdown report.

    This endpoint orchestrates the full agent pipeline:
    planner → searcher → retriever → writer → critic (with revision loop).
    """
    if _compiled_graph is None:
        raise HTTPException(status_code=503, detail="Agent graph not initialized.")

    start = time.monotonic()
    logger.info("research_request_received", topic=request.topic)

    try:
        # Invoke the compiled LangGraph agent.
        initial_state = AgentState(
            topic=request.topic,
            sub_questions=[],
            search_results=[],
            retrieved_chunks=[],
            draft_report="",
            critic_score=0.0,
            critic_feedback="",
            iteration=0,
            final_report="",
            error_count=0,
            last_error=None,
        )

        result = await _compiled_graph.ainvoke(initial_state)  # type: ignore[union-attr]

        elapsed = time.monotonic() - start
        report = result.get("final_report", result.get("draft_report", ""))
        iterations = result.get("iteration", 0)

        AGENT_RESEARCH_TOTAL.labels(status="success").inc()
        AGENT_RESEARCH_DURATION.observe(elapsed)

        logger.info(
            "research_request_complete",
            topic=request.topic,
            iterations=iterations,
            report_length=len(report),
            duration=round(elapsed, 3),
        )

        return ResearchResponse(
            topic=request.topic,
            report=report,
            iterations=iterations,
            duration_seconds=round(elapsed, 3),
        )

    except Exception as exc:
        elapsed = time.monotonic() - start
        AGENT_RESEARCH_TOTAL.labels(status="error").inc()
        AGENT_RESEARCH_DURATION.observe(elapsed)

        logger.error(
            "research_request_failed",
            topic=request.topic,
            error=str(exc),
            duration=round(elapsed, 3),
        )
        raise HTTPException(
            status_code=500,
            detail=f"Research pipeline failed: {exc}",
        ) from exc

