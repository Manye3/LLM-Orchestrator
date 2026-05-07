# 🤖 Multi-Agent LLM Orchestration & Evaluation System

A containerized, production-grade multi-agent system with dynamic routing, self-improving evaluation, tool orchestration, and real-time streaming.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)
![Docker](https://img.shields.io/badge/Docker-Compose-blue)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-blue)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## ⚡ Quick Start (5 Minutes)

### Prerequisites
- Docker & Docker Compose installed
- Git

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/Manye3/llm-orchestrator.git
cd llm-orchestrator

# 2. Copy environment file
cp .env.example .env

# 3. Start everything
docker compose up --build
```

That's it. The system starts in **mock LLM mode** by default — no API key needed.

- **API Docs**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health

### Using a Real LLM

```bash
# Edit .env and set:
OPENAI_API_KEY=sk-your-real-key
MOCK_LLM=false
```

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                      Docker Compose                          │
│                                                              │
│  ┌────────┐  ┌────────┐  ┌──────────┐  ┌───────────────┐   │
│  │FastAPI  │  │Celery  │  │PostgreSQL│  │Redis          │   │
│  │API      │──│Worker  │──│Database  │  │Broker + Cache │   │
│  │Server   │  │        │  │          │  │               │   │
│  └────┬───┘  └───┬────┘  └──────────┘  └───────────────┘   │
│       │SSE       │                                           │
│       ▼          ▼                                           │
│  ┌──────────────────────────────────────────────────────┐   │
│  │              Orchestrator Engine                      │   │
│  │                                                       │   │
│  │  ┌─────────┐ ┌─────────┐ ┌────────┐ ┌─────────┐    │   │
│  │  │Decomp   │ │Retrieval│ │Critique│ │Synthesis│    │   │
│  │  │Agent    │ │Agent    │ │Agent   │ │Agent    │    │   │
│  │  └─────────┘ └─────────┘ └────────┘ └─────────┘    │   │
│  │  ┌──────────┐ ┌────────┐                             │   │
│  │  │Compress  │ │Meta    │                             │   │
│  │  │Agent     │ │Agent   │                             │   │
│  │  └──────────┘ └────────┘                             │   │
│  │                                                       │   │
│  │  ┌──────────────────────────────────────────────┐    │   │
│  │  │           Tool Registry                       │    │   │
│  │  │ WebSearch │ CodeExec │ DataSQL │ SelfReflect │    │   │
│  │  └──────────────────────────────────────────────┘    │   │
│  │                                                       │   │
│  │  ┌──────────────────────────────────────────────┐    │   │
│  │  │      Context Budget Manager (tiktoken)        │    │   │
│  │  └──────────────────────────────────────────────┘    │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐   │
│  │               Evaluation Engine                       │   │
│  │  15 Test Cases → 6-Dim Scoring → Self-Improving Loop │   │
│  └──────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────┘
```

---

## 🤖 Agents

### Master Orchestrator
**Decision boundary**: Receives every query. Uses LLM reasoning to produce a dynamic routing plan (not hardcoded). Decides which agents run, in what order, with what budget.

### Decomposition Agent
**Decision boundary**: Invoked for complex or ambiguous queries. Breaks them into typed sub-tasks (factual/analytical/creative/retrieval/code) with an explicit dependency DAG. Topologically sorts to ensure correct execution order.

### Retrieval Agent (RAG)
**Decision boundary**: Invoked when information retrieval is needed. Performs **multi-hop reasoning**: retrieves initial chunks, reasons over them, retrieves follow-up chunks, then forms an answer with per-chunk citations.

### Critique Agent
**Decision boundary**: Reviews EVERY other agent's output. Assigns per-claim confidence scores (0.0-1.0). Flags **specific text spans** it disagrees with — not whole outputs.

### Synthesis Agent
**Decision boundary**: Always runs last. Merges all agent outputs, resolves contradictions flagged by critique, produces a provenance map linking each sentence to its source.

### Compression Agent
**Decision boundary**: Triggered automatically when any agent exceeds its token budget. Lossless for structured data (JSON, scores, citations), lossy only for conversational filler.

### Meta Agent
**Decision boundary**: Runs after each eval. Reads failure cases, identifies worst prompt by dimension, proposes rewrites. Never auto-applies — requires human approval.

---

## 🔧 Tools

| Tool | Purpose | Failure Modes |
|------|---------|---------------|
| **Web Search** | Structured results with URLs & relevance scores | timeout → empty results; empty → suggestion; malformed → error |
| **Code Executor** | Sandboxed Python execution (stdout/stderr/exit_code) | timeout → kill process; syntax error → malformed; security → blocked |
| **Data Lookup** | NL-to-SQL over local SQLite (products, employees, sales) | timeout → error; no results → empty; bad query → malformed |
| **Self-Reflection** | Reads own previous outputs, detects contradictions | timeout → error; no outputs → empty; missing agent → malformed |

All tools support **up to 2 retries** with modified input, each logged separately.

---

## 📡 API Endpoints

| # | Method | Path | Description |
|---|--------|------|-------------|
| 1 | POST | `/api/v1/query` | Submit query → SSE stream with real-time agent activity |
| 2 | GET | `/api/v1/jobs/{job_id}/trace` | Full execution trace for a job |
| 3 | GET | `/api/v1/eval/latest` | Latest eval run by category & dimension |
| 4 | POST | `/api/v1/prompts/review` | Approve/reject prompt rewrite |
| 5 | POST | `/api/v1/eval/rerun-failed` | Re-eval on failed cases with approved prompts |

All error responses include: `error_code` (machine-readable), `message` (human-readable), `job_id`.

Interactive docs at: http://localhost:8000/docs

---

## 📊 Evaluation Pipeline

### 15 Test Cases

| Category | Count | Purpose |
|----------|-------|---------|
| **Baseline** | 5 | Known correct answers for baseline scoring |
| **Ambiguous** | 5 | Underspecified inputs testing decomposition quality |
| **Adversarial** | 5 | Prompt injections, false premises, contradiction triggers |

### 6 Scoring Dimensions

1. **Answer Correctness** — keyword overlap with expected answer
2. **Citation Accuracy** — provenance entries reference valid chunks
3. **Contradiction Resolution** — flagged issues actually resolved
4. **Tool Efficiency** — penalizes unnecessary calls and retries
5. **Budget Compliance** — tracks policy violations
6. **Critique Agreement** — agreement rate with final output

Each score includes a **numeric value** AND a **written justification**.

### Self-Improving Loop

1. Meta-agent reads failure cases after each eval
2. Identifies worst-performing prompt by dimension
3. Proposes rewrite with structured diff + justification
4. Human approves/rejects via API endpoint
5. If approved, re-eval runs on previously failed cases
6. Performance delta is logged

---

## 🐳 Docker Services

| Service | Image | Purpose |
|---------|-------|---------|
| `api` | Custom (Python 3.11) | FastAPI server with Uvicorn |
| `worker` | Custom (Python 3.11) | Celery background worker |
| `db` | postgres:16-alpine | PostgreSQL database |
| `redis` | redis:7-alpine | Celery broker + cache |

All services include health checks. `docker compose up` starts everything.

---

## 🧪 Running Tests

```bash
# Install dependencies locally
pip install -r requirements.txt

# Run all tests
pytest tests/ -v

# Run specific test module
pytest tests/test_tools.py -v
pytest tests/test_evaluation.py -v
```

---

## 🚨 Known Limitations

1. **Mock LLM mode**: The deterministic mock produces reasonable but simplified outputs. Real LLM integration requires prompt engineering iteration.

2. **Single-node deployment**: The current Docker Compose setup runs on a single machine. Production would need Kubernetes for horizontal scaling.

3. **In-memory job storage**: The API uses in-memory dicts for job tracking in the demo. Full PostgreSQL integration exists in models but the API shortcuts for simplicity.

4. **Token counting accuracy**: tiktoken is accurate for GPT models but may drift for other providers.

5. **Self-reflection tool**: Uses keyword-based contradiction detection. Production would need semantic similarity comparison.

6. **Evaluation scoring**: Heuristic-based. Production would benefit from human-calibrated rubrics and LLM-as-judge patterns.

---

## 🔮 What I'd Build Next

1. **LangGraph integration**: Replace the custom orchestrator with LangGraph for more sophisticated state management and cyclic workflows
2. **Vector database**: Replace the simple keyword search with FAISS or ChromaDB for real embedding-based retrieval
3. **LLM-as-Judge scoring**: Use a separate LLM to evaluate answer quality with structured rubrics
4. **Prometheus + Grafana**: Add production-grade metrics and dashboards
5. **WebSocket upgrade**: Replace SSE with WebSockets for bidirectional communication
6. **Rate limiting**: Add per-user rate limiting and cost tracking
7. **Multi-provider LLM support**: Support Anthropic, Google, and open-source models
8. **A/B testing framework**: Run prompt variants side-by-side and compare statistically

---

## 📁 Project Structure

```
llm-orchestrator/
├── docker-compose.yml          # 4-service container setup
├── Dockerfile                  # Multi-stage build (API + Worker)
├── requirements.txt            # Python dependencies
├── .env.example                # Environment template
├── src/
│   ├── main.py                 # FastAPI entry point
│   ├── config.py               # Pydantic Settings
│   ├── database.py             # Async SQLAlchemy
│   ├── worker.py               # Celery background worker
│   ├── agents/                 # All agent implementations
│   ├── tools/                  # Tool system with failure contracts
│   ├── context/                # Budget manager
│   ├── evaluation/             # Test cases, scorer, harness
│   ├── streaming/              # SSE event emitter
│   ├── schemas/                # Pydantic models
│   ├── models/                 # SQLAlchemy ORM
│   ├── api/                    # Router + error handling
│   └── logging_config/         # Structured JSON logging
├── tests/                      # pytest test suite
├── docs/
│   └── AI_ATTESTATION.md       # AI tool usage documentation
└── alembic/                    # Database migrations
```

---

## License

MIT
