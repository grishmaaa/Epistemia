"""FastAPI application entrypoint for the AutoResearch Agent.

Provides:
  POST /research  — Submit a research topic, get a cited markdown report.
  GET  /health    — Liveness / readiness check.
  GET  /metrics   — Prometheus metrics exposition.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import structlog
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from prometheus_client import generate_latest
from pydantic import BaseModel, Field

from app.config import get_settings
from app.logging_config import setup_logging

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

logger = structlog.stdlib.get_logger(__name__)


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
    settings = get_settings()
    setup_logging(log_level=settings.log_level, log_format=settings.log_format)
    logger.info(
        "autoresearch_agent_starting",
        provider=settings.llm_api_provider,
        model=settings.llm_model_name,
    )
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

    NOTE: Stub implementation — will be wired to the LangGraph agent in Phase 3.
    """
    logger.info("research_request_received", topic=request.topic)

    # TODO(phase3): Wire to the compiled LangGraph agent.
    raise HTTPException(
        status_code=501,
        detail="Agent pipeline not yet implemented. Coming in Phase 3.",
    )
