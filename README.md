# Autonomous Research Agent

A production-ready multi-agent research system that automatically searches the web, extracts information, reasons about content, and generates structured reports with citations.

## Features

- **Multi-Agent Orchestration**: Custom orchestration engine with planner, search, scraper, RAG, writer, and critic agents
- **Temporal Workflows**: Durable, deterministic workflows with step-level persistence
- **RAG System**: Qdrant vector database with embedding-based retrieval
- **Model Output Validation**: Agent-aware validation with self-healing capabilities
- **Security**: Advisory security flags with prompt injection detection, sanitization, and citation validation
- **State Management**: Lean state with external persistence for history and traces
- **Cost Guardrails**: Built-in limits for cost, steps, and runtime
- **Retrieval Quality Feedback**: Automatic re-search when retrieval quality is low
- **Streaming**: Real-time updates via SSE
- **Observability**: OpenTelemetry tracing, Prometheus metrics, structured logging

## Architecture

The system uses a custom orchestration engine (not LangGraph) for full control, with Temporal workflows ensuring durability. Each agent execution is a separate activity, providing step-level retry and observability.

## Tech Stack

- **Python 3.11+**
- **FastAPI** - API framework
- **Temporal** - Workflow orchestration
- **Groq** - Chat (Llama 4 Scout); **Gemini** - Embeddings (gemini-embedding-001)
- **PostgreSQL** - Metadata and structured storage
- **Qdrant** - Vector database
- **Redis** - Caching and rate limiting

## Quick Start

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set up environment variables (see `.env.example`)

3. Run database migrations:
```bash
alembic upgrade head
```

4. Start services with Docker Compose:
```bash
docker-compose up -d
```

5. Start the API:
```bash
uvicorn src.api.main:app --reload
```

## Project Structure

See the plan file for detailed structure. Key directories:
- `src/agents/` - Agent implementations
- `src/orchestration/` - Custom orchestration engine
- `src/workflows/` - Temporal workflows and activities
- `src/rag/` - RAG system with embeddings
- `src/validation/` - Output validation and self-healing
- `src/security/` - Security modules
- `src/persistence/` - External state persistence

## API Endpoints

- `POST /api/v1/research` - Submit research query
- `GET /api/v1/jobs/{job_id}` - Get job status
- `GET /api/v1/jobs/{job_id}/state` - Get current state (via Temporal query)
- `GET /api/v1/jobs/{job_id}/trace` - Get execution trace
- `GET /api/v1/reports/{report_id}` - Get final report

## Troubleshooting: "Stuck" at a step

The job state you see (e.g. `step_count: 1`, `current_agent: "planner"`) is the **last completed** step. The next step (e.g. **search**) may still be **running** or **retrying**—state only updates when that activity finishes.

**How to tell if something is wrong:**

1. **Worker logs** (terminal where you run `make run-worker`):
   - You should see `Executing agent: search (job_id=...)` when the next step starts.
   - On success: `Completed agent: search in X.Xs`.
   - On failure: `Agent activity failed: search ...` and a traceback (e.g. search API error, timeout).
   - If you see no new "Executing agent" line for a long time, the worker may not be picking up tasks (check Temporal and task queue).

2. **Typical causes when stuck after planner:**
   - **Search activity** runs 4 web searches (main query + 3 subtasks); each has a 10s timeout. Slow or failing `TAVILY_API_KEY` / `SERPAPI_KEY` can cause long waits or retries (up to 3 attempts per activity).
   - Missing or invalid search API key: worker will log `Agent activity failed: search ... ValueError: Either SERPAPI_KEY or TAVILY_API_KEY must be set...` or an API error.

3. **Temporal Web UI**: Included in Docker Compose. With `docker compose -f docker/docker-compose.yml up` (or `make` if it starts compose), the UI is at **http://localhost:8080**. Open **Workflows**, find your run by workflow ID (use the job `job_id`), and inspect **Event History** for activity results, failures, and why a run might be stuck.

4. **Job status API**: `GET /api/v1/jobs/{job_id}` returns `status: "running"` while the workflow is active. If the workflow has failed, query can fail and the API falls back to `describe()` and may return `status: "failed"` with an error in `state._error` or `metrics.error`.

**Gemini 429 (rate limit) during RAG step:** Embeddings use the Gemini API. The app uses **limit-based** rate limiting (rolling windows for RPM, TPM, RPD) and stays well below the API caps (100 RPM, 30k TPM, 1K RPD). You can tune in `.env`:

- `GEMINI_EMBED_RPM_LIMIT` – requests per minute (default `5`; free tier is often lower).
- `GEMINI_EMBED_MIN_INTERVAL_SECONDS` – minimum seconds between requests to avoid burst 429 (default `4`).
- `GEMINI_EMBED_RPD_LIMIT` – requests per 24h (default `800`).
- `GEMINI_EMBED_TPM_LIMIT` – tokens per minute cap (default `15000`; API peak is 30k). Tokens estimated at ~3 chars/token.
- `GEMINI_EMBED_BATCH_SIZE` – texts per batch (default `5`).
- `GEMINI_EMBED_429_MAX_RETRIES` – retries on 429 before failing (default `3`).

If you still hit limits, lower the limits above or increase retries.

## License

MIT

