# AutoResearch Agent

> **A production-grade multi-agent research pipeline**: submit a topic → get a cited markdown report.

Built with **LangGraph** for agent orchestration, **ChromaDB** for hybrid RAG, and external LLM APIs (OpenAI / Groq / Together / Mistral) — no GPU required.

---

## Architecture

```mermaid
graph LR
    subgraph "External"
        API["LLM API<br/>(OpenAI / Groq / Together)"]
    end
    subgraph "Agent Pipeline"
        P[Planner] -->|sub-questions| S[Searcher]
        S -->|papers + PDFs| R[Retriever]
        R -->|chunks| W[Writer]
        W -->|draft| C[Critic]
        C -->|"score < 7"| W
        C -->|"score ≥ 7"| OUT[Final Report]
    end
    subgraph "Data Layer"
        S -->|ArXiv + S2| ARXIV[ArXiv API]
        S -->|ArXiv + S2| S2[Semantic Scholar]
        R -->|ingest + retrieve| CHROMA[(ChromaDB)]
    end
    W -->|LLM call| API
    C -->|LLM call| API
    P -->|LLM call| API
```

### Pipeline Flow

| Step | Node | What it does |
|------|------|-------------|
| 1 | **Planner** | Decomposes the topic into 3-5 focused sub-questions via LLM |
| 2 | **Searcher** | Parallel search across ArXiv + Semantic Scholar, downloads top-5 PDFs |
| 3 | **Retriever** | Ingests PDFs into ChromaDB, runs hybrid dense+sparse+rerank retrieval |
| 4 | **Writer** | Synthesizes a cited markdown report from retrieved chunks |
| 5 | **Critic** | Scores the draft on completeness, accuracy, and citation quality (1-10) |
| 6 | **Revision** | If score < 7.0 and iterations < 3, writer revises with critic feedback |

---

## Quick Start

### Prerequisites

- **Docker** and **Docker Compose** installed
- An **LLM API key** (OpenAI, Groq, Together, or Mistral)

### 4 Commands from Clone to Running

```bash
# 1. Clone
git clone https://github.com/your-username/with-api-rag-pipeline.git
cd with-api-rag-pipeline

# 2. Configure
cp .env.example .env
# Edit .env and paste your LLM_API_KEY

# 3. Launch
docker compose up -d

# 4. Run a research query
curl -X POST http://localhost:8200/research \
  -H 'Content-Type: application/json' \
  -d '{"topic": "Recent advances in efficient attention mechanisms"}' \
  --max-time 300
```

### Local Development (without Docker)

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements-dev.txt

# Run tests (no API key needed — all mocked)
pytest tests/ -v --timeout=30

# Lint + type check
ruff check app/ tests/
mypy app/ --ignore-missing-imports

# Start the server (requires .env with API key + running ChromaDB)
uvicorn app.main:app --host 0.0.0.0 --port 8200 --reload
```

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/research` | Submit a topic, receive a cited markdown report |
| `GET` | `/health` | Liveness check |
| `GET` | `/metrics` | Prometheus metrics |

### `POST /research`

**Request:**
```json
{
  "topic": "Recent advances in efficient attention mechanisms"
}
```

**Response:**
```json
{
  "topic": "Recent advances in efficient attention mechanisms",
  "report": "# Recent Advances in Efficient Attention Mechanisms\n\n## Introduction\n...",
  "iterations": 2,
  "duration_seconds": 45.2
}
```

---

## Project Structure

```
with-api-rag-pipeline/
├── app/
│   ├── config.py                  # Pydantic Settings (env vars)
│   ├── logging_config.py          # structlog (JSON/console)
│   ├── metrics.py                 # Prometheus metrics (9 metrics)
│   ├── main.py                    # FastAPI: /research, /health, /metrics
│   ├── tools/
│   │   ├── llm_client.py          # Multi-provider LLM (retry, circuit breaker)
│   │   ├── arxiv_client.py        # ArXiv search + PDF download
│   │   └── semantic_scholar.py    # Semantic Scholar API
│   ├── rag/
│   │   ├── chunker.py             # Recursive text splitter
│   │   ├── ingest.py              # PDF → ChromaDB pipeline
│   │   └── retriever.py           # Hybrid dense+sparse+rerank
│   └── graph/
│       ├── state.py               # AgentState TypedDict
│       ├── builder.py             # LangGraph compilation
│       ├── edges.py               # Conditional routing
│       └── nodes/
│           ├── planner.py         # Topic → sub-questions
│           ├── searcher.py        # ArXiv + S2 parallel search
│           ├── retriever.py       # Ingest + retrieve
│           ├── writer.py          # Cited report generation
│           └── critic.py          # 3-axis evaluation
├── tests/                         # 62 unit tests (all mocked)
├── observability/                 # Prometheus + Grafana configs
├── Dockerfile                     # Python 3.11-slim
├── docker-compose.yml             # 4 services (agent, chromadb, prometheus, grafana)
└── PHASE1_NOTES.md                # Detailed build notes (all phases)
```

---

## Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **LLM** | OpenAI SDK (multi-provider) | Text generation via API |
| **Orchestration** | LangGraph | Agent graph with conditional loops |
| **Vector Store** | ChromaDB | Dense embedding storage + retrieval |
| **Embeddings** | all-MiniLM-L6-v2 (384-dim) | Sentence embeddings (CPU) |
| **Sparse Retrieval** | BM25 (rank-bm25) | Keyword-based retrieval |
| **Reranking** | ms-marco-MiniLM-L-6-v2 | Cross-encoder reranking |
| **PDF Parsing** | PyMuPDF | PDF text extraction |
| **Search APIs** | ArXiv + Semantic Scholar | Academic paper discovery |
| **Web Framework** | FastAPI | REST API |
| **Monitoring** | Prometheus + Grafana | Metrics + dashboards |
| **Logging** | structlog | Structured JSON logging |
| **Testing** | pytest + respx | Unit tests with mocked APIs |
| **Linting** | ruff + mypy | Code quality + type safety |

---

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| **External LLM API** (not self-hosted) | No GPU needed, swappable providers, $0.01-0.10/query |
| **Hybrid retrieval** (dense + sparse + rerank) | Dense catches semantics, BM25 catches keywords, cross-encoder provides precision |
| **Reciprocal Rank Fusion** | Provider-agnostic score normalization across dense and sparse rankings |
| **Circuit breaker on LLM** | Prevents cascade failures — fast-fails for 30s after 5 consecutive errors |
| **Critic passes on error** | Returns score 10.0 on LLM failure to prevent infinite revision loops |
| **`total=False` TypedDict** | LangGraph nodes can return partial state updates |
| **Mocked unit tests** | Fast (2.7s), free (no API keys), CI-safe |

---

## Observability

### Grafana Dashboard

After `docker compose up`, visit **http://localhost:3000** (admin/admin):

- **LLM API**: Request rate, latency p50/p95/p99, token usage
- **Agent**: Research requests, iterations, per-node execution time
- **RAG**: Retrieval latency, documents and chunks ingested

### Prometheus Metrics

9 metrics exposed at `GET /metrics`:

```
llm_api_request_total{provider, model, status}
llm_api_request_duration_seconds{provider, model}
llm_api_tokens_total{provider, model, type}
agent_research_total{status}
agent_research_duration_seconds
agent_iterations_total
agent_node_duration_seconds{node}
rag_ingest_total
rag_retrieval_duration_seconds
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_API_PROVIDER` | `openai` | `openai`, `groq`, `together`, `mistral`, `custom` |
| `LLM_API_KEY` | — | **Required.** Your API key. |
| `LLM_MODEL_NAME` | `gpt-4o-mini` | Model to use |
| `LLM_MAX_TOKENS` | `2048` | Max output tokens |
| `LLM_TEMPERATURE` | `0.3` | Sampling temperature |
| `CHROMA_HOST` | `chromadb` | ChromaDB hostname |
| `CHROMA_PORT` | `8300` | ChromaDB port |
| `CRITIC_THRESHOLD` | `7.0` | Min score to accept draft |
| `MAX_ITERATIONS` | `3` | Max revision loops |

---

## Testing

```bash
# Run all unit tests (no API key needed)
pytest tests/ -v --timeout=30

# 62 tests across 12 test files:
#   Phase 2 (tools + RAG): 36 tests
#   Phase 3 (graph nodes):  26 tests

# Lint
ruff check app/ tests/

# Type check
mypy app/ --ignore-missing-imports
```

### E2E Smoke Test (requires running stack)

```bash
docker compose up -d
bash scripts/test_e2e.sh "attention mechanisms in transformers"
```

---

## License

MIT
