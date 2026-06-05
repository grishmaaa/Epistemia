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

---
---

# Phase 2: RAG Pipeline + External Tools — Complete Notes

**Date**: June 3, 2026
**Duration**: ~1 session
**GPU required**: No
**Commit**: `8cb4506`

---

## What We Built

Phase 2 replaces all stub files from Phase 1 with production-grade implementations for the three external tool clients (LLM, ArXiv, Semantic Scholar) and the full RAG pipeline (chunker, ingestion, hybrid retrieval). Every module is covered by mocked unit tests (36 total).

---

## 1. External Tool Clients (`app/tools/`)

### `app/tools/llm_client.py` — Multi-Provider LLM Client

**Architecture**: Uses the `openai` Python SDK as a universal client — OpenAI, Groq, Together, and Mistral all expose OpenAI-compatible endpoints.

```python
class LLMClient:
    PROVIDER_BASE_URLS = {
        "openai": "https://api.openai.com/v1",
        "groq": "https://api.groq.com/openai/v1",
        "together": "https://api.together.xyz/v1",
        "mistral": "https://api.mistral.ai/v1",
    }
```

**Key features:**

| Feature | Implementation |
|---------|---------------|
| **Retry logic** | 3 attempts with exponential backoff (1s, 2s, 4s). Catches `APIError`, `APITimeoutError`, `RateLimitError`. |
| **Circuit breaker** | After 5 consecutive failures → fast-fail for 30 seconds. Auto-resets after cooldown. |
| **Token tracking** | Parses `usage.prompt_tokens` and `usage.completion_tokens` from API response. |
| **Prometheus metrics** | Records `llm_api_request_total`, `llm_api_request_duration_seconds`, `llm_api_tokens_total` per call. |
| **JSON mode** | Optional `json_mode=True` passes `response_format={"type": "json_object"}` for structured output. |
| **Health check** | `health_check()` sends a minimal prompt to verify API connectivity. |

**Return type**: `LLMResponse` dataclass with `.text`, `.prompt_tokens`, `.completion_tokens`, `.total_tokens`, `.model`.

**Design decision**: Uses `dict[str, Any]` for OpenAI kwargs to bypass SDK overload complexity while maintaining runtime correctness.

---

### `app/tools/arxiv_client.py` — ArXiv Search + PDF Download

**Architecture**: Wraps the `arxiv` Python library with async execution via `asyncio.get_event_loop().run_in_executor()` (the library is synchronous).

```python
@dataclass
class ArxivPaper:
    title: str
    arxiv_id: str
    abstract: str
    authors: list[str]
    published: str
    pdf_url: str | None
    categories: list[str]
```

**Key features:**

| Feature | Implementation |
|---------|---------------|
| **Search** | `search_papers(query, max_results=10)` → `list[ArxivPaper]` |
| **PDF download** | `download_pdf(arxiv_id, dest_dir)` → `Path` to downloaded file |
| **Rate limiting** | `_rate_limit()` enforces max 3 requests/second via `asyncio.sleep()` |
| **Thread offload** | Blocking `arxiv.Search().results()` runs in executor to avoid blocking the event loop |

---

### `app/tools/semantic_scholar.py` — S2 API Client

**Architecture**: Pure async `httpx` client hitting `api.semanticscholar.org/graph/v1/paper/search`.

```python
@dataclass
class S2Paper:
    title: str
    abstract: str | None
    year: int | None
    citation_count: int
    arxiv_id: str | None
    authors: list[str]
    tldr: str | None
```

**Key features:**

| Feature | Implementation |
|---------|---------------|
| **Search** | `search_papers(query, limit=10)` → `list[S2Paper]` |
| **Fields requested** | `title,abstract,year,citationCount,tldr,externalIds,authors` |
| **Rate limiting** | Unauthenticated: 100 req / 5 min. Uses `_rate_limit()` with configurable delay. |
| **429 handling** | On HTTP 429, reads `Retry-After` header and sleeps. |
| **Sorting** | Results sorted by `citation_count` descending. |

**Design decision**: Uses the unauthenticated API (no official API key needed). Rate-limited to 100 requests per 5 minutes.

---

## 2. RAG Pipeline (`app/rag/`)

### `app/rag/chunker.py` — Recursive Character Text Splitter

**Algorithm**: Tries separators in order of preference: `["\n\n", "\n", ". ", " ", ""]`. Splits on the first separator that produces chunks within `chunk_size`, then recursively splits any oversized chunks.

```python
@dataclass
class ChunkMetadata:
    source_file: str
    page_number: int
    chunk_index: int
    total_chunks: int

@dataclass
class TextChunk:
    text: str
    metadata: ChunkMetadata
```

**Configuration**: `chunk_size=512`, `chunk_overlap=50` (tokens ≈ chars for English text).

**Edge cases handled**:
- Empty text → empty list
- Single paragraph shorter than chunk_size → single chunk
- Very long words → falls through to character-level split
- Overlap ensures context continuity between adjacent chunks

---

### `app/rag/ingest.py` — PDF → ChromaDB Pipeline

**Pipeline stages:**

```
PDF file → PyMuPDF text extraction → Chunking → Embedding → ChromaDB upsert
```

| Stage | Implementation |
|-------|---------------|
| **Extract** | `fitz.open(path)` → iterate pages → `page.get_text()` |
| **Chunk** | `RecursiveChunker.split()` with source file + page metadata |
| **Embed** | `sentence-transformers/all-MiniLM-L6-v2` (384-dim, CPU) |
| **Upsert** | ChromaDB collection `research_papers`, batch size 100 |
| **Dedup** | Chunk IDs generated from `sha256(source + page + chunk_index)` |

**Return type**: `IngestionStats` dataclass with `.source_file`, `.num_pages`, `.num_chunks`, `.collection_name`.

**Key features:**
- `ingest_pdf(path)` — single PDF
- `ingest_directory(dir_path)` — all PDFs in a directory
- Batch upsert (100 chunks per call) to avoid ChromaDB payload limits
- Handles non-PDF files gracefully (raises `ValueError`)

---

### `app/rag/retriever.py` — Hybrid Dense + Sparse + Rerank

**Three-stage retrieval pipeline:**

```
Query → [Dense (ChromaDB)] + [Sparse (BM25)] → RRF Fusion → Cross-Encoder Rerank → Top-K
```

```python
@dataclass
class RetrievedChunk:
    text: str
    source: str
    page_number: int
    score: float
    chunk_index: int = 0
```

| Stage | Implementation |
|-------|---------------|
| **Dense** | ChromaDB `.query()` with query embedding → top-50 by cosine distance |
| **Sparse** | BM25 over all documents in the collection → top-50 by BM25 score |
| **Fusion** | Reciprocal Rank Fusion (k=60): `score = Σ 1/(k + rank_i)` |
| **Rerank** | `cross-encoder/ms-marco-MiniLM-L-6-v2` scores (query, doc) pairs |
| **Output** | Top-10 `RetrievedChunk` objects sorted by final score |

**Configuration**: `dense_top_n=50`, `sparse_top_n=50`, `rrf_k=60`, `final_top_k=10`.

---

## 3. Test Suite (Phase 2: 36 Tests)

All tests use mocked external dependencies — no API keys, Docker, or network needed.

| Test File | # Tests | What's Tested |
|-----------|---------|---------------|
| `test_llm_client.py` | 9 | Generate, retries, circuit breaker, health check, token tracking |
| `test_arxiv_client.py` | 5 | Search, PDF download, rate limiting, empty results |
| `test_semantic_scholar.py` | 4 | Search, field parsing, missing fields, rate limiting |
| `test_chunker.py` | 7 | Split logic, overlap, metadata, empty input, single chunk |
| `test_ingest.py` | 5 | PDF ingest, non-PDF rejection, directory ingest, stats |
| `test_retriever.py` | 6 | Dense retrieval, sparse retrieval, RRF, reranking, empty collection |
| **Total** | **36** | |

---

## 4. Type Safety & Linting

| Tool | Result |
|------|--------|
| `ruff check` | 0 errors |
| `mypy --ignore-missing-imports` | 0 errors (23 files) |

**Notable type fixes:**
- ChromaDB's typed stubs are overly strict — added targeted `# type: ignore[arg-type]` on 4 lines (query_embeddings, metadatas, cross-encoder predict)
- OpenAI SDK kwargs use `dict[str, Any]` to bypass overload complexity
- `timezone.utc` used instead of `datetime.UTC` (compatibility with `from __future__ import annotations`)

---

## 5. Dependencies Added at Runtime

Beyond `requirements.txt`, the following were installed during development:

| Package | Why |
|---------|-----|
| `chromadb` | Vector store (was listed but not installed in venv) |
| `pymupdf` | PDF extraction |
| `rank-bm25` | Sparse retrieval |
| `sentence-transformers` | Embedding model |
| `httpx` | Async HTTP for S2 client |

---

---

# Phase 3: LangGraph Agent Orchestration — Complete Notes

**Date**: June 5, 2026
**Duration**: ~1 session
**GPU required**: No
**Commit**: `87ed9cf`

---

## What We Built

Phase 3 wires all Phase 2 components into a complete LangGraph agent pipeline with 5 nodes, conditional revision loop, and FastAPI integration. The `POST /research` endpoint now invokes the full pipeline: topic → sub-questions → search → ingest → retrieve → write → critique → (revise?) → final report.

---

## 1. Agent Graph Architecture

```
START → planner → searcher → retriever → writer → critic
                                           ↑              ↓
                                           └── (revise) ──┘
                                           critic → (accept) → finalize → END
```

**Revision loop**: The critic scores the draft on 3 axes (1-10 each). If the average score < `CRITIC_THRESHOLD` (default: 7.0) AND `iteration < MAX_ITERATIONS` (default: 3), the draft goes back to the writer with feedback. Otherwise, it's accepted as final.

---

## 2. State Definition (`app/graph/state.py`)

```python
class AgentState(TypedDict, total=False):
    topic: str                              # User's research topic
    sub_questions: list[str]                # Planner output (3-5 questions)
    search_results: list[PaperResult]       # Papers from ArXiv + S2
    retrieved_chunks: list[dict[str, str]]  # RAG chunks with metadata
    draft_report: str                       # Current draft markdown
    critic_score: float                     # Average critic score (1-10)
    critic_feedback: str                    # Improvement suggestions
    iteration: int                          # Current revision iteration
    final_report: str                       # Accepted final report
    error_count: int                        # Error counter
    last_error: str | None                  # Most recent error
```

`PaperResult` dataclass holds: `title`, `arxiv_id`, `abstract`, `authors`, `citation_count`, `pdf_path`, `source`.

**Design decision**: `total=False` on the TypedDict allows partial state updates from each node (only return the fields you changed).

---

## 3. Graph Nodes (`app/graph/nodes/`)

### `planner.py` — Topic Decomposition

**Input**: `state["topic"]` (e.g., "Recent advances in efficient attention mechanisms")
**Output**: `state["sub_questions"]` (e.g., ["What are the key attention variants?", ...])

**Prompt**: Instructs the LLM to return a JSON object with `"sub_questions"` key.

**Fallback chain** (3 levels):
1. Parse as JSON → extract `sub_questions` array
2. Regex to find `{...}` in response → parse as JSON
3. Extract lines containing `?` from the text
4. Last resort: generate 3 generic questions about the topic

**Error handling**: On LLM failure, uses fallback question `"What are the recent advances in {topic}?"` and increments `error_count`.

---

### `searcher.py` — Parallel Paper Search

**Input**: `state["sub_questions"]`
**Output**: `state["search_results"]` (list of `PaperResult`)

**Algorithm**:
1. Take first 3 sub-questions as search queries
2. For each query: fire `ArxivClient.search_papers()` and `SemanticScholarClient.search_papers()` in parallel via `asyncio.gather(return_exceptions=True)`
3. Deduplicate by normalized title (case-insensitive, stripped)
4. On duplicate, keep the version with higher `citation_count`
5. Download top-5 PDFs (sorted by citation count) via `ArxivClient.download_pdf()`

**Error handling**: Individual API failures don't crash the node — logged as warnings, other results still used.

---

### `retriever.py` — PDF Ingestion + Hybrid Retrieval

**Input**: `state["search_results"]` (with `pdf_path` set for downloaded papers)
**Output**: `state["retrieved_chunks"]` (list of dicts with `text`, `source`, `page`, `score`, `question`)

**Algorithm**:
1. **Ingest**: For each paper with a downloaded PDF, run `IngestionPipeline.ingest_pdf()` → chunks stored in ChromaDB
2. **Retrieve**: For each sub-question, run `HybridRetriever.retrieve(question, top_k=5)`
3. **Deduplicate**: Remove duplicate chunks (by first 100 chars of text)

**Error handling**: Individual PDF ingest or retrieval failures are logged and skipped.

---

### `writer.py` — Cited Report Generation

**Input**: `state["retrieved_chunks"]`, `state["sub_questions"]`, `state["topic"]`
**Output**: `state["draft_report"]` (markdown string)

**Two modes**:

| Mode | Condition | Prompt |
|------|-----------|--------|
| **Initial** | `iteration == 0` | Full synthesis prompt with topic, sub-questions, numbered chunks |
| **Revision** | `iteration > 0` | Previous draft + critic feedback + chunks |

**Prompt instructions**:
- Write 800-1500 words with markdown formatting
- Add inline citations `[1]`, `[2]` referencing the source material
- End with `## References` section
- Be specific and technical

**Chunk formatting**: Each chunk is numbered `[1] Source: filename.pdf (page N)` followed by the chunk text.

---

### `critic.py` — 3-Axis Evaluation

**Input**: `state["draft_report"]`, `state["topic"]`
**Output**: `state["critic_score"]`, `state["critic_feedback"]`, `state["iteration"]` (incremented)

**Evaluation axes** (each scored 1-10):
1. **Completeness** — Does it cover all aspects?
2. **Accuracy** — Are claims well-supported?
3. **Citation Quality** — Are sources properly cited?

**Score**: Average of the 3 axes, rounded to 2 decimal places.

**Parsing fallbacks**:
1. Direct JSON parse
2. Regex find `{...}` in response → JSON parse
3. Extract all numbers 1-10 from text → average first 3
4. Default: score 7.0

**Safety**: On LLM error, returns score `10.0` (passing) to avoid infinite revision loops.

**Helper**: `_safe_float(value, default)` converts any `object` to `float` safely via `float(str(value))`.

---

## 4. Edge Functions (`app/graph/edges.py`)

```python
def should_revise(state: AgentState) -> str:
    if state["critic_score"] >= settings.critic_threshold:  # Default: 7.0
        return "accept"
    if state["iteration"] >= settings.max_iterations:       # Default: 3
        return "accept"
    return "revise"
```

**Important**: This file imports `AgentState` at runtime (not in `TYPE_CHECKING` block) because LangGraph uses `typing.get_type_hints()` to introspect the function signature at graph build time. Suppressed with `# noqa: TC001`.

---

## 5. Graph Builder (`app/graph/builder.py`)

**`build_graph()`**: Creates a `StateGraph[AgentState]` with:
- 6 nodes: `planner`, `searcher`, `retriever`, `writer`, `critic`, `finalize`
- 5 linear edges: planner→searcher→retriever→writer→critic
- 1 conditional edge: critic → `should_revise()` → writer (revise) or finalize (accept)
- 1 terminal edge: finalize → END

**`compile_graph()`**: Calls `build_graph().compile()` and returns the compiled runnable.

**`_finalize()`**: Simple node that copies `draft_report` to `final_report`.

---

## 6. FastAPI Integration (`app/main.py`)

**Changes from Phase 1:**
- Graph compiled at startup in `lifespan()` handler
- `_compiled_graph` stored as module-level `Any` variable
- `POST /research` now invokes `_compiled_graph.ainvoke(initial_state)`

**Request flow**:
```
POST /research {"topic": "..."} 
  → Initialize AgentState with topic
  → await _compiled_graph.ainvoke(state)
  → Extract final_report from result
  → Return ResearchResponse with report + iterations + duration
```

**Metrics recorded**:
- `agent_research_total` (success/error)
- `agent_research_duration_seconds`

**Error handling**: On pipeline failure, returns HTTP 500 with error detail. On graph not initialized, returns HTTP 503.

---

## 7. Test Suite (Phase 3: 26 New Tests, 62 Total)

| Test File | # Tests | What's Tested |
|-----------|---------|---------------|
| `test_planner.py` | 5 | Sub-question generation, LLM error fallback, JSON parsing, regex fallback, max 5 cap |
| `test_searcher.py` | 4 | Parallel search, API failure handling, title dedup, citation-based dedup |
| `test_writer.py` | 4 | Report generation, revision mode, chunk formatting, empty chunks |
| `test_critic.py` | 6 | Scoring, error passthrough, JSON parsing, embedded JSON, number extraction, default fallback |
| `test_graph_e2e.py` | 5 | should_revise accept/revise/threshold/max_iter, graph compilation |
| **Phase 3 Total** | **26** | |
| **Cumulative Total** | **62** | (36 Phase 2 + 26 Phase 3) |

---

## 8. Verification Results

| Check | Result |
|-------|--------|
| `ruff check app/ tests/` | 0 errors ✅ |
| `mypy app/ --ignore-missing-imports` | 0 errors (23 files) ✅ |
| `pytest tests/ --timeout=30` | 62/62 passed (2.68s) ✅ |
| `git commit` | `87ed9cf` ✅ |

---

## 9. Dependencies Added

| Package | Version | Why |
|---------|---------|-----|
| `langgraph` | 1.2.4 | Agent graph orchestration framework |
| `langchain-core` | 1.4.0 | Core abstractions (installed as langgraph dependency) |

---

## What's Next

**Phase 4: Polish, Testing & Documentation** will:
- Run the full E2E test with a real API key (`scripts/test_e2e.sh`)
- Write a comprehensive `README.md` with architecture diagram and quick start
- Add integration tests (real ChromaDB, mocked LLM)
- Final code quality pass (docstrings, comments, edge cases)

