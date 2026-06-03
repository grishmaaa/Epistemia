# Phase 1: Project Scaffolding & Dev Environment — Complete Notes

**Date**: June 3, 2026
**Duration**: ~1 session
**GPU required**: No

---

## What We Built

Phase 1 is pure scaffolding — no business logic yet. The goal was to create a clean, buildable repository that anyone can clone and immediately understand. Every file exists, every dependency is pinned, Docker validates, and CI is configured.

---

## 1. Repository Initialization

### Git
- Initialized a fresh git repo at `/home/grishma/Desktop/with-api-rag-pipeline/`
- Default branch: `master`
- Initial commit: `453100b` — 49 files, 1115 insertions

### `.gitignore`
Standard Python ignores plus project-specific exclusions:
- `__pycache__/`, `*.pyc`, `*.so`, `*.egg-info/`, `dist/`, `build/`
- `venv/`, `.venv/`, `env/`
- `.env` (secrets — never committed)
- `outputs/`, `*.pdf`, `downloads/` (generated artifacts)
- `chroma_data/` (local vector store data)
- `.mypy_cache/`, `.ruff_cache/`, `.pytest_cache/`
- `grafana_data/`, `prometheus_data/` (Docker volume data)
- IDE files (`.vscode/`, `.idea/`)

### `.env.example`
Documented template with every environment variable the system needs. Users copy this to `.env` and fill in their values. Variables are grouped into sections:

| Section | Variables |
|---------|-----------|
| **LLM API** | `LLM_API_PROVIDER` (default: openai), `LLM_API_KEY`, `LLM_API_BASE_URL`, `LLM_MODEL_NAME` (default: gpt-4o-mini), `LLM_MAX_TOKENS`, `LLM_TEMPERATURE` |
| **RAG & Vector Store** | `CHROMA_HOST`, `CHROMA_PORT`, `EMBEDDING_MODEL` |
| **Search APIs** | `SEMANTIC_SCHOLAR_API_KEY` (optional) |
| **Agent Config** | `CRITIC_THRESHOLD` (default: 7.0), `MAX_ITERATIONS` (default: 3) |
| **Observability** | `LOG_LEVEL`, `LOG_FORMAT` |

---

## 2. Directory Structure

```
with-api-rag-pipeline/
├── app/                          # Main application package
│   ├── __init__.py               # "AutoResearch Agent — Multi-agent research pipeline."
│   ├── config.py                 # Pydantic Settings — loads all env vars
│   ├── logging_config.py         # structlog setup (JSON or console mode)
│   ├── metrics.py                # Prometheus metric definitions
│   ├── main.py                   # FastAPI app with /health, /metrics, /research
│   ├── tools/                    # External service clients
│   │   ├── __init__.py           # "External tool clients: LLM API, ArXiv, Semantic Scholar."
│   │   ├── llm_client.py         # [STUB] OpenAI-compatible LLM client
│   │   ├── arxiv_client.py       # [STUB] ArXiv search + PDF download
│   │   └── semantic_scholar.py   # [STUB] S2 API client
│   ├── rag/                      # Retrieval-Augmented Generation pipeline
│   │   ├── __init__.py           # "RAG pipeline: chunking, ingestion, and hybrid retrieval."
│   │   ├── chunker.py            # [STUB] Text splitting
│   │   ├── ingest.py             # [STUB] PDF → chunks → ChromaDB
│   │   └── retriever.py          # [STUB] Hybrid dense+sparse+rerank
│   └── graph/                    # LangGraph agent orchestration
│       ├── __init__.py           # "LangGraph agent orchestration: planner → searcher → ..."
│       ├── state.py              # [STUB] AgentState TypedDict
│       ├── builder.py            # [STUB] Graph compilation
│       ├── edges.py              # [STUB] Conditional routing
│       └── nodes/                # Individual agent nodes
│           ├── __init__.py       # "Agent graph nodes: planner, searcher, retriever, writer, critic."
│           ├── planner.py        # [STUB] Topic → sub-questions
│           ├── searcher.py       # [STUB] ArXiv + S2 search
│           ├── retriever.py      # [STUB] PDF ingest + hybrid retrieval
│           ├── writer.py         # [STUB] Cited report synthesis
│           └── critic.py         # [STUB] Score + feedback
├── tests/                        # Test suite
│   ├── __init__.py
│   ├── conftest.py               # Shared fixtures (FastAPI TestClient)
│   ├── test_llm_client.py        # [STUB]
│   ├── test_arxiv_client.py      # [STUB]
│   ├── test_semantic_scholar.py  # [STUB]
│   ├── test_chunker.py           # [STUB]
│   ├── test_ingest.py            # [STUB]
│   ├── test_retriever.py         # [STUB]
│   ├── test_planner.py           # [STUB]
│   ├── test_searcher.py          # [STUB]
│   ├── test_writer.py            # [STUB]
│   ├── test_critic.py            # [STUB]
│   └── test_graph_e2e.py         # [STUB]
├── observability/
│   ├── prometheus/
│   │   └── prometheus.yml        # Scrape config for agent:8200
│   └── grafana/
│       ├── provisioning/
│       │   ├── datasources/
│       │   │   └── prometheus.yml  # Auto-configure Prometheus datasource
│       │   └── dashboards/
│       │       └── dashboard.yml   # Auto-load dashboards from /var/lib/grafana/dashboards
│       └── dashboards/
│           └── autoresearch.json   # Pre-built 9-panel dashboard
├── scripts/
│   └── test_e2e.sh               # End-to-end smoke test script
├── .github/
│   └── workflows/
│       └── ci.yml                # GitHub Actions: ruff, mypy, pytest
├── Dockerfile                    # Python 3.11-slim, uvicorn entrypoint
├── docker-compose.yml            # 4 services + 3 volumes + 1 network
├── requirements.txt              # 15 pinned production dependencies
├── requirements-dev.txt          # 6 additional dev dependencies
├── pyproject.toml                # ruff, mypy, pytest configuration
├── .env.example                  # Environment variable template
└── .gitignore                    # Python + project-specific ignores
```

**Total: 15 directories, 46 source files** (+ .git, .env)

---

## 3. Dependency Files

### `requirements.txt` — Production (15 packages, all exact-pinned)

| Package | Version | Purpose |
|---------|---------|---------|
| `fastapi` | 0.112.2 | Web framework for the agent API |
| `uvicorn[standard]` | 0.30.6 | ASGI server |
| `openai` | 1.42.0 | OpenAI-compatible LLM API client |
| `langgraph` | 0.2.14 | Agent graph orchestration |
| `langchain-core` | 0.2.38 | Core abstractions for LangGraph |
| `httpx` | 0.27.2 | Async HTTP client (for S2 API, etc.) |
| `chromadb` | 0.5.5 | Vector store for RAG |
| `sentence-transformers` | 3.0.1 | Embedding model (all-MiniLM-L6-v2) |
| `rank-bm25` | 0.2.2 | BM25 sparse retrieval |
| `pymupdf` | 1.24.9 | PDF text extraction |
| `arxiv` | 2.1.3 | ArXiv API wrapper |
| `prometheus-client` | 0.20.0 | Metrics exposition |
| `structlog` | 24.4.0 | Structured logging |
| `pydantic` | 2.8.2 | Data validation |
| `pydantic-settings` | 2.4.0 | Settings management from env vars |

### `requirements-dev.txt` — Development (inherits production + adds 6)

| Package | Version | Purpose |
|---------|---------|---------|
| `pytest` | 8.3.2 | Test framework |
| `pytest-asyncio` | 0.23.8 | Async test support |
| `pytest-timeout` | 2.3.1 | Test timeout enforcement |
| `pytest-cov` | 5.0.0 | Coverage reporting |
| `respx` | 0.21.1 | Mock httpx requests in tests |
| `ruff` | 0.6.2 | Linter + formatter |
| `mypy` | 1.11.2 | Static type checker |

### `pyproject.toml` — Tool Configuration

**Ruff** (linter):
- Target: Python 3.11
- Line length: 100
- Rules enabled: `E, W, F, I, N, UP, B, SIM, TCH, RUF`
- Ignored: `E501` (line length — handled by formatter), `B008` (FastAPI `Depends` pattern)
- isort configured with `app` as first-party

**mypy** (type checker):
- Strict mode enabled
- Pydantic plugin active
- Third-party libraries with missing stubs are ignored (chromadb, rank_bm25, fitz, arxiv, sentence_transformers, langgraph, langchain_core)

**pytest**:
- Test paths: `tests/`
- Async mode: `auto` (no need for `@pytest.mark.asyncio` on every test)
- Custom markers: `integration`, `e2e`

---

## 4. Application Source Files (With Logic)

### `app/config.py` — Pydantic Settings

Full configuration class that loads from environment variables or `.env` file:

```python
class Settings(BaseSettings):
    llm_api_provider: Literal["openai", "groq", "together", "mistral", "custom"] = "openai"
    llm_api_key: str = ""
    llm_api_base_url: str = "https://api.openai.com/v1"
    llm_model_name: str = "gpt-4o-mini"
    llm_max_tokens: int = 2048
    llm_temperature: float = 0.3
    chroma_host: str = "chromadb"
    chroma_port: int = 8300
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    semantic_scholar_api_key: str | None = None
    critic_threshold: float = 7.0
    max_iterations: int = 3
    log_level: str = "INFO"
    log_format: Literal["json", "console"] = "json"
```

Key design decision: defaults are set so the app starts without a `.env` file (except `LLM_API_KEY` which must be provided).

### `app/logging_config.py` — Structured Logging

Uses `structlog` with two rendering modes:
- **`json`** (production): Machine-parseable JSON lines — for log aggregation
- **`console`** (development): Colored, human-readable console output

Configures:
- ISO timestamp on every log line
- Log level, stack info, exception info
- Context variables (via `structlog.contextvars`)
- Noisy third-party loggers (`uvicorn.access`, `httpx`, `chromadb`, `sentence_transformers`) suppressed to WARNING

### `app/metrics.py` — Prometheus Metrics

Three metric groups defined:

**LLM API metrics:**
- `llm_api_request_total` — Counter with labels: `provider`, `model`, `status`
- `llm_api_request_duration_seconds` — Histogram, buckets: 0.5s to 120s
- `llm_api_tokens_total` — Counter with labels: `provider`, `model`, `type` (prompt/completion)

**Agent pipeline metrics:**
- `agent_research_total` — Counter with label: `status`
- `agent_research_duration_seconds` — Histogram, buckets: 10s to 600s
- `agent_iterations_total` — Counter (total writer-critic loops)
- `agent_node_duration_seconds` — Summary with label: `node`

**RAG metrics:**
- `rag_ingest_total` — Counter (documents ingested)
- `rag_ingest_chunks_total` — Counter (chunks ingested)
- `rag_retrieval_duration_seconds` — Histogram, buckets: 0.1s to 5s

### `app/main.py` — FastAPI Application

**Schemas defined:**
- `ResearchRequest` — `topic: str` (3-500 chars)
- `ResearchResponse` — `topic`, `report`, `iterations`, `duration_seconds`
- `HealthResponse` — `status`, `service`, `version`

**Lifespan handler:**
- On startup: loads settings, configures logging, logs provider + model
- On shutdown: logs shutdown event

**Endpoints:**
- `GET /health` → returns `{"status": "ok", "service": "autoresearch-agent", "version": "0.1.0"}`
- `GET /metrics` → Prometheus text exposition format
- `POST /research` → **Currently returns HTTP 501** with message "Agent pipeline not yet implemented. Coming in Phase 3." This is intentional — it's a stub that will be wired to the LangGraph agent later.

### `tests/conftest.py` — Shared Fixtures

Provides a `client` fixture wrapping FastAPI's `TestClient` for synchronous endpoint testing.

---

## 5. Stub Files

All future implementation files exist with descriptive docstrings but no logic. This ensures:
- The directory structure is complete from day one
- Imports won't break as we build
- `ruff` and `mypy` can run against the full project
- Any developer can read the docstring and understand what each file will do

### Tools (Phase 2)
| File | Docstring |
|------|-----------|
| `tools/llm_client.py` | "Multi-provider LLM API client using OpenAI-compatible endpoints. Supports OpenAI, Groq, Together, and Mistral APIs..." |
| `tools/arxiv_client.py` | "ArXiv API client for academic paper search and PDF download. Rate limit: max 3 req/sec..." |
| `tools/semantic_scholar.py` | "Semantic Scholar API client. Uses unauthenticated API with 100 req / 5 min rate limit..." |

### RAG (Phase 2)
| File | Docstring |
|------|-----------|
| `rag/chunker.py` | "Text chunking for RAG ingestion. Recursive character-based text splitting..." |
| `rag/ingest.py` | "PDF ingestion pipeline: extract → chunk → embed → store in ChromaDB..." |
| `rag/retriever.py` | "Hybrid retriever: dense (ChromaDB) + sparse (BM25) + reranking..." |

### Graph Nodes (Phase 3)
| File | Docstring |
|------|-----------|
| `graph/state.py` | "Agent state definition for the LangGraph research pipeline." |
| `graph/builder.py` | "LangGraph compilation and graph construction. Builds the agent graph..." |
| `graph/edges.py` | "Conditional edge functions for the agent graph. Controls the writer-critic revision loop..." |
| `graph/nodes/planner.py` | "Planner node: decomposes a research topic into sub-questions." |
| `graph/nodes/searcher.py` | "Searcher node: queries ArXiv and Semantic Scholar for relevant papers." |
| `graph/nodes/retriever.py` | "Retriever node: ingests PDFs and runs hybrid retrieval." |
| `graph/nodes/writer.py` | "Writer node: synthesizes a cited research report from retrieved chunks." |
| `graph/nodes/critic.py` | "Critic node: scores the draft report and provides revision feedback." |

### Tests (Phase 2-3)
12 stub test files, one per module. All contain just a docstring: `"Stub test files — implemented in later phases."`

---

## 6. Docker

### `Dockerfile`

```dockerfile
FROM python:3.11-slim AS base
```

- Base image: `python:3.11-slim` (minimal Debian-based Python)
- System deps installed: `build-essential`, `libffi-dev` (needed by PyMuPDF and sentence-transformers native extensions)
- Dependencies installed via `pip install --no-cache-dir -r requirements.txt`
- Application code copied: `COPY app/ ./app/`
- Port exposed: `8200`
- Health check: every 30s, hits `http://localhost:8200/health` via Python urllib
- Entrypoint: `uvicorn app.main:app --host 0.0.0.0 --port 8200 --workers 1`
  - Single worker because the agent pipeline is async and stateful (LangGraph state + ChromaDB connections)

### `docker-compose.yml`

Four services on a shared bridge network (`autoresearch`):

**1. `agent`** (our app)
- Built from local `Dockerfile`
- Port: `8200:8200`
- Loads `.env` file
- Overrides `CHROMA_HOST=chromadb`, `CHROMA_PORT=8300` (container networking)
- Depends on `chromadb` being healthy before starting
- Restart policy: `unless-stopped`

**2. `chromadb`** (vector store)
- Image: `chromadb/chroma:0.5.5`
- Port: `8300:8000` (ChromaDB's internal port is 8000, we expose as 8300)
- Persistent volume: `chroma_data` mounted at `/chroma/chroma`
- Environment: `IS_PERSISTENT=TRUE`, `ANONYMIZED_TELEMETRY=FALSE`
- Health check: `curl -f http://localhost:8000/api/v1/heartbeat` every 15s

**3. `prometheus`** (metrics collection)
- Image: `prom/prometheus:v2.54.0`
- Port: `9090:9090`
- Config mounted read-only from `./observability/prometheus/prometheus.yml`
- Data volume: `prometheus_data`
- Retention: 7 days (`--storage.tsdb.retention.time=7d`)

**4. `grafana`** (dashboards)
- Image: `grafana/grafana:11.1.4`
- Port: `3000:3000`
- Provisioning files mounted read-only (datasources + dashboard config)
- Dashboard JSON mounted read-only
- Data volume: `grafana_data`
- Default credentials: `admin/admin`
- Depends on `prometheus`

**Volumes**: `chroma_data`, `prometheus_data`, `grafana_data` — all Docker-managed named volumes.

**Verification**: `docker compose config` validates cleanly ✅

---

## 7. Observability

### Prometheus (`observability/prometheus/prometheus.yml`)

```yaml
global:
  scrape_interval: 15s
  evaluation_interval: 15s

scrape_configs:
  - job_name: "autoresearch-agent"
    static_configs:
      - targets: ["agent:8200"]
    metrics_path: /metrics
```

Scrapes our agent's `/metrics` endpoint every 15 seconds using the Docker network hostname `agent`.

### Grafana Provisioning

**Datasource** (`provisioning/datasources/prometheus.yml`):
- Configures Prometheus at `http://prometheus:9090` as the default datasource
- Auto-loaded on Grafana first boot — no manual setup needed

**Dashboard provider** (`provisioning/dashboards/dashboard.yml`):
- Points Grafana to `/var/lib/grafana/dashboards` directory
- Auto-reloads every 30 seconds
- Allows UI edits

### Pre-built Dashboard (`dashboards/autoresearch.json`)

9 panels organized in rows:

| Panel | Type | Metric | Position |
|-------|------|--------|----------|
| LLM API — Request Rate | timeseries | `rate(llm_api_request_total[5m])` | Top-left |
| LLM API — Latency (p50/p95/p99) | timeseries | `histogram_quantile(...)` on `llm_api_request_duration_seconds` | Top-right |
| LLM API — Token Usage | timeseries | `rate(llm_api_tokens_total[5m])` by type | Mid-left |
| Agent — Research Requests | stat | `agent_research_total` | Mid-center |
| Agent — Total Iterations | stat | `agent_iterations_total` | Mid-right |
| Agent — Node Execution Time | timeseries | `agent_node_duration_seconds` avg by node | Bottom-left |
| Agent — Pipeline Duration | timeseries | p95 of `agent_research_duration_seconds` | Bottom-right |
| RAG — Retrieval Latency | timeseries | p95 of `rag_retrieval_duration_seconds` | Row 4 left |
| RAG — Documents & Chunks Ingested | stat | `rag_ingest_total`, `rag_ingest_chunks_total` | Row 4 right |

Dashboard UID: `autoresearch-dashboard`, tagged: `autoresearch`, `llm`, `rag`.

---

## 8. CI Pipeline (`.github/workflows/ci.yml`)

Triggered on: push to `main`, PRs against `main`.

**Steps:**
1. Checkout code
2. Set up Python 3.11
3. Cache pip dependencies (keyed on `requirements-dev.txt` hash)
4. Install all dev dependencies
5. **Lint**: `ruff check app/ tests/`
6. **Type check**: `mypy app/ --ignore-missing-imports`
7. **Unit tests**: `pytest tests/ -v --timeout=30 -m "not integration and not e2e"`

Environment variables set for CI: `LLM_API_KEY=test-key-ci`, `LLM_API_PROVIDER=openai`, `LLM_MODEL_NAME=gpt-4o-mini` — these allow the Settings class to instantiate without a real `.env` file.

Tests marked `integration` or `e2e` are excluded from CI (they need Docker/real APIs).

---

## 9. E2E Smoke Test Script (`scripts/test_e2e.sh`)

A bash script that validates the full running stack:

1. **Health check**: `GET /health` → expects `{"status":"ok"}`
2. **Metrics check**: `GET /metrics` → expects `llm_api_request_total` present
3. **Research request**: `POST /research` with a topic → expects a `report` field in response
4. **Report validation**: checks word count ≥ 200 and presence of citation brackets `[...]`

Configurable via env vars: `BASE_URL` (default: `http://localhost:8200`), accepts topic as first arg.

Made executable: `chmod +x scripts/test_e2e.sh`.

---

## 10. Verification Results

| Check | Result |
|-------|--------|
| `tree -I '__pycache__\|*.pyc\|.git'` | 15 directories, 46 files ✅ |
| `docker compose config` | Validates cleanly (after creating `.env` from `.env.example`) ✅ |
| `git status` | 49 files staged ✅ |
| `git commit` | `453100b` — "feat: Phase 1 — project scaffolding, Docker, CI, observability" ✅ |

---

## What's Next

**Phase 2: RAG Pipeline + External Tools** will implement the actual logic in:
- `app/tools/llm_client.py` — OpenAI API client with retries + circuit breaker
- `app/tools/arxiv_client.py` — ArXiv search + PDF download
- `app/tools/semantic_scholar.py` — S2 API client with rate limiting
- `app/rag/chunker.py` — Recursive text splitting
- `app/rag/ingest.py` — PDF → ChromaDB pipeline
- `app/rag/retriever.py` — Hybrid dense+sparse+rerank retrieval
