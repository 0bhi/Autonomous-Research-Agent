# Autonomous Research Agent

A production-ready multi-agent research system that automatically searches the web, extracts information from the open internet, reasons about it, and produces well-structured research reports with citations – backed by Temporal workflows, Groq (Llama 4 Scout) for reasoning, Gemini for embeddings, and a modern Next.js dashboard.

---

## Overview

This project is a **full-stack autonomous research engine** designed to be both:

- **A serious, observable backend system** (Temporal, Postgres, Qdrant, Redis, OpenTelemetry, Prometheus)
- **A portfolio-quality product** with a **Next.js 16** web UI, authentication, usage limits, cost tracking, and PDF report export.

At a high level, when you submit a research query:

1. A **Temporal workflow** is started for that job.
2. A set of **specialized agents** (planner, search, scraper, RAG, writer, critic) collaborate to plan, search, extract, retrieve, write, and evaluate.
3. All steps are **validated**, optionally **self-healed**, and audited.
4. State, execution traces, and costs are persisted to Postgres.
5. The final report is stored and can be downloaded as a **PDF**.
6. A **web dashboard** and **SSE streaming endpoint** show live job status and metrics.

You can use this as:

- A standalone research backend for your own UI or integrations.
- A reference implementation for building **multi-agent, workflow-driven AI systems**.
- A demo/portfolio project that showcases real production patterns (guardrails, rate limiting, cost tracking, observability).

---

## Key Features

- **Multi-Agent Orchestration**
  - Custom orchestration engine (not LangGraph) with distinct agents:
    - `planner` – decomposes the query into actionable subtasks.
    - `search` – runs multiple web searches across query + subtasks.
    - `scraper` – fetches and normalizes page content from selected URLs.
    - `rag` – performs embedding-based retrieval over indexed content.
    - `writer` – synthesizes a structured, citation-rich report.
    - `critic` – evaluates report quality and surfaces issues.
  - Each agent call is a **Temporal activity** with its own retries, timeouts, and metrics.

- **Durable Temporal Workflows**
  - Core workflow defined in `ResearchWorkflow.run`:
    - Deterministic orchestration loop with `OrchestrationEngine`.
    - Step-level **state snapshots** persisted to Postgres.
    - Queryable workflow state and metrics (`get_current_state`, `get_metrics`).
  - Guardrails on:
    - **Cost** (`max_cost`)
    - **Steps** (`max_steps`)
    - **Runtime** (`max_runtime_minutes`)

- **RAG System**
  - Embeddings via **Gemini** (`GeminiEmbeddingProvider`) with conservative, configurable rate limits.
  - Vector storage and retrieval through **Qdrant**.
  - Automatic **retrieval quality scoring**; low-confidence results can trigger a **re-search** activity to improve context.

- **Model Output Validation & Self-Healing**
  - Each agent has a **validator** (`validation.agent_validators`) that checks:
    - Schema correctness
    - Semantic sanity
    - Completeness
    - Potential hallucinations
  - If output is invalid:
    - A **self-healing** step (`SelfHealing`) re-prompts the model with structured feedback.
    - Healing attempts are capped per agent (`MAX_HEAL_ATTEMPTS`) to avoid infinite loops.

- **Security & Safety**
  - Central `SecurityFlagManager` tracks security-related flags:
    - Prompt injection indicators
    - Suspicious URLs or content
    - Citation anomalies
  - Security summaries are merged across steps and stored as part of the query state and audit log.

- **State, Traces, and Audit Logging**
  - **State snapshots** for each step (`save_state_snapshot` activity).
  - **Execution trace** of each agent step (input, output, duration, status) via `record_execution_trace`.
  - **Audit log** entries with full security flags via `log_audit_entry`.
  - All of this is queryable through `/api/v1/jobs/...` endpoints and can be surfaced in the dashboard.

- **Cost & Usage Guardrails**
  - Global **cost tracking** per job (`record_job_cost`).
  - Per-user **usage limits** (queries per day, tokens per month).
  - **Provider-aware** budgeting for Groq (chat) and Gemini (embeddings) with environment-controlled rate limits.

- **Streaming & Dashboard**
  - SSE endpoint (`/api/v1/streaming/jobs/{job_id}/stream`) pushes:
    - Initial state & metrics
    - Incremental updates when the step count changes
    - Completion event
  - Next.js 16 webapp (`webapp/`) shows:
    - Live job progression
    - Historical jobs and reports
    - Usage limits and cost by provider

- **Observability**
  - **Logging**: structured logging with configurable level/format (`LOG_LEVEL`, `LOG_FORMAT`).
  - **Tracing**: OpenTelemetry tracing initialized at API startup.
  - **Metrics**: Prometheus-compatible metrics via `setup_metrics`.
  - **Temporal Web UI** (`http://localhost:8080`) for workflow introspection.

---

## System Architecture

Conceptually, the system looks like this:

- **Client / Web UI**
  - Next.js app (`webapp/`) communicates with the FastAPI backend.
  - Uses **NextAuth** for sessions; backend supports both:
    - Bearer JWT (NextAuth session token)
    - API keys (`X-API-Key`) for programmatic access.

- **API Layer (FastAPI)**
  - Entry point: `src/api/main.py`.
  - Routers:
    - `research` – submit research jobs.
    - `jobs` – list jobs, get status, stop/delete jobs, view state history, trace, and audit log.
    - `streaming` – server-sent events for job progress.
    - `users` – create users, login, usage & cost endpoints, API key management.
    - `reports` – list reports, fetch report content, download PDF.
    - `dev` – development utilities.
  - Cross-cutting middleware:
    - CORS for local frontends.
    - Global **rate limiting** (`RateLimitMiddleware`) with `RATE_LIMIT_REQUESTS_PER_MINUTE`.
    - Auth via **Bearer token** (NextAuth session) or **`X-API-Key`**.

- **Workflow Orchestration (Temporal)**
  - Workflow definition: `src/workflows/research_workflow.py`
    - Maintains `ResearchState` containing:
      - Query, subtasks, search results
      - Scraped content, retrieved context, report, citations
      - Evaluation, security flags, cost & tokens, step count
    - Deterministically selects the next agent using `OrchestrationEngine`.
    - Persists snapshots, traces, audit logs, and aggregated cost.
    - Generates PDFs at the end of successful runs.

- **Agents & Tools**
  - Agents in `src/agents/` use a shared **LLM provider abstraction**:
    - `GroqProvider` for chat (Llama 4 Scout).
    - `GeminiEmbeddingProvider` for embeddings.
  - Web search tool (`WebSearchTool`) powers search and re-search activities.

- **Persistence Layer**
  - **PostgreSQL**:
    - Users, jobs, reports, cost tracking, state history, execution trace, audit log, API keys, usage stats.
  - **Qdrant**:
    - Stores embeddings and metadata for retrieved documents.
  - **Redis**:
    - Caching (e.g. usage stats) and rate limiting primitives.

- **Infrastructure (Docker Compose)**
  - See `docker/docker-compose.yml`:
    - `postgres` – application database.
    - `qdrant` – vector database.
    - `redis` – cache + rate limiting.
    - `temporal` – Temporal server.
    - `temporal-ui` – Temporal Web UI on port `8080`.

---

## Research Workflow (Step-by-Step)

Simplified flow inside `ResearchWorkflow.run`:

1. **Initialize State**
   - Create a `ResearchState` with the original query and user id.
   - Persist an initial snapshot to the database.

2. **Orchestration Loop**
   - On each iteration:
     - Check guardrails (cost, steps, runtime); terminate if exceeded.
     - `OrchestrationEngine.select_next_agent(state)` chooses the next agent.
     - `AgentInputBuilder` builds a minimal input for that agent.

3. **Execute Agent**
   - Call `execute_agent_activity` as a Temporal activity with retries and timeout.
   - Agents run against the composite provider (Groq + Gemini).
   - Result includes:
     - `output` – structured payload (subtasks, search_results, report, etc.).
     - `cost`, `duration`, `metadata`, `security_flags`.

4. **Validate & Self-Heal**
   - `validate_agent_output` runs an agent-aware validator.
   - If invalid:
     - Optionally call `self_heal_agent_output` to re-prompt with validation feedback.
     - Re-validate; abort further healing when `MAX_HEAL_ATTEMPTS` is reached.

5. **Retrieval Quality Feedback (RAG)**
   - When the `rag` agent runs:
     - `score_retrieval_quality` evaluates diversity, coverage, and confidence.
     - If confidence < `MIN_RETRIEVAL_CONFIDENCE`, a `re_search_activity` is triggered to fetch more/better sources.

6. **Update State & Persist**
   - `_update_state_deterministically` applies changes based on agent type:
     - Planner → `subtasks`
     - Search → `search_results`
     - Scraper → `scraped_content`
     - RAG → `retrieved_context`
     - Writer → `report` + `citations`
     - Critic → `evaluation`
   - Cost & total tokens are incremented.
   - Security flags are deduplicated and merged into a summary.
   - A **new state snapshot** is saved and the queryable `state` + `metrics` are synced.
   - Execution trace and audit log entries are recorded.

7. **Completion**
   - When `OrchestrationEngine` decides to terminate:
     - Mark workflow as complete and sync final state/metrics.
     - Record a **single aggregated cost row** for the job.
     - Generate a **PDF** from the report + citations (if available).
     - Mark the job as `completed` in the DB.

The entire run is then explorable via:

- `/api/v1/jobs/{job_id}` – current (or last known) state and metrics.
- `/api/v1/jobs/{job_id}/state/history` – timeline of saved state snapshots.
- `/api/v1/jobs/{job_id}/trace` – execution trace (per-agent steps).
- `/api/v1/jobs/{job_id}/audit` – security/audit log.

---

## Tech Stack

- **Language & Runtime**
  - Python 3.11+

- **Backend**
  - **FastAPI** – REST API + documentation.
  - **Temporal** – workflow orchestration and durability.
  - **PostgreSQL** – primary database for jobs, users, reports, logs.
  - **Qdrant** – vector search for embeddings.
  - **Redis** – cache and rate-limiting backend.

- **Models & RAG**
  - **Groq** (`meta-llama/llama-4-scout-17b-16e-instruct`) – main reasoning model.
  - **Gemini** (`gemini-embedding-001`) – embeddings via REST API.

- **Frontend**
  - **Next.js 16** (`webapp/`) with:
    - React 19
    - NextAuth for authentication
    - Tailwind + shadcn for UI components

- **Observability**
  - OpenTelemetry tracing.
  - Prometheus metrics.
  - Temporal Web UI.

---

## Getting Started

### 1. Prerequisites

- **Python**: 3.11+
- **Node.js**: 20+ (for the Next.js webapp)
- **Docker & Docker Compose**: for Postgres, Qdrant, Redis, Temporal, Temporal UI
- **API keys**:
  - Groq – `GROQ_API_KEY`
  - Gemini – `GEMINI_API_KEY` or `GOOGLE_API_KEY`
  - Web search – `SERPAPI_KEY` or `TAVILY_API_KEY`

### 2. Environment Configuration

Create a `.env` file at the project root. At minimum you will need:

- **Database / Storage**
  - `POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`
  - `QDRANT_HOST`, `QDRANT_PORT`
  - `REDIS_HOST`, `REDIS_PORT`

- **Temporal**
  - `TEMPORAL_HOST` (e.g. `localhost:7233`)
  - `TEMPORAL_NAMESPACE` (usually `default`)

- **LLM / Embeddings**
  - `GROQ_API_KEY`
  - Optional Groq rate limits:
    - `GROQ_RPM_LIMIT`, `GROQ_RPD_LIMIT`, `GROQ_TPM_LIMIT`, `GROQ_TPD_LIMIT`
  - `GEMINI_API_KEY` or `GOOGLE_API_KEY`
  - Gemini embedding rate limits (see `GeminiEmbeddingProvider` for defaults):
    - `GEMINI_EMBED_RPM_LIMIT` (default `50`)
    - `GEMINI_EMBED_RPD_LIMIT` (default `850`)
    - `GEMINI_EMBED_TPM_LIMIT` (default `15000`, hard-capped at `30000`)
    - `GEMINI_EMBED_BATCH_SIZE` (default `5`)
    - `GEMINI_EMBED_MIN_INTERVAL_SECONDS` (default `1.2`)
    - `GEMINI_EMBED_429_MAX_RETRIES` (default `3`)

- **Search**
  - `SERPAPI_KEY` or `TAVILY_API_KEY`

- **Backend**
  - `RATE_LIMIT_REQUESTS_PER_MINUTE` – global per-IP request limit (e.g. `60`)
  - `LOG_LEVEL` – e.g. `INFO`, `DEBUG`
  - `LOG_FORMAT` – e.g. `json` or `plain`
  - `PDF_OUTPUT_DIR` – directory to store generated PDFs (default `/tmp`)

- **Web / Auth**
  - `NEXTAUTH_SECRET` – must match the value in `webapp/.env.local`

> Tip: check `src/models/providers/*`, `src/api/main.py`, and `src/workflows/research_workflow.py` for additional, optional tuning variables.

### 3. Install Python Dependencies

From the project root:

```bash
pip install -r requirements.txt
```

### 4. Run Database Migrations

Make sure Postgres is reachable (see next step for Docker).

```bash
alembic upgrade head
```

### 5. Start Infrastructure (Postgres, Qdrant, Redis, Temporal)

From the project root:

```bash
docker compose -f docker/docker-compose.yml up -d
```

This starts:

- Postgres on `5432`
- Qdrant on `6333`
- Redis on `6379`
- Temporal on `7233`
- Temporal UI on `8080` (`http://localhost:8080`)

### 6. Run the API Server

In a new terminal:

```bash
uvicorn src.api.main:app --reload
```

The API will be available at `http://localhost:8000`.

OpenAPI docs:

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

Health check:

- `GET http://localhost:8000/health`

### 7. Run the Temporal Worker

In another terminal, start the worker that executes research workflows:

```bash
python -m src.workflows.worker
```

This process listens on the `research-queue` task queue and runs all agent activities.

### 8. Run the Web UI (Optional but Recommended)

From the project root:

```bash
cd webapp
npm install
npm run dev
```

Then open `http://localhost:3000` in your browser.

Ensure `webapp/.env.local` has `NEXTAUTH_SECRET` that matches `.env` used by the API.

---

## Authentication Model

Most API endpoints require an authenticated user. Authentication is handled in `src/api/middleware/auth.py` and supports two mechanisms:

1. **Bearer Token (NextAuth session)**
   - `Authorization: Bearer <JWT>`
   - JWT is issued by NextAuth in the webapp and validated using `NEXTAUTH_SECRET`.

2. **API Key**
   - `X-API-Key: ra_...` (managed API key) or a legacy key stored on the `User` model.
   - Managed API keys are stored hashed (with a prefix for lookup) and never returned again after creation.

User and key management endpoints (all under `/api/v1`):

- `POST /users` – create a user (email + optional usage limits).
- `POST /users/login` – log in by email; returns an `api_key` for legacy clients.
- `GET /users/me/usage` – usage stats (cached through Redis).
- `GET /users/me/costs` – cost breakdown over the last 30 days.
- `GET /users/me/api-keys` – list masked API keys.
- `POST /users/me/api-keys` – create a new managed API key.
- `DELETE /users/me/api-keys/{key_id}` – revoke an API key.

---

## Core API Endpoints

All routes below are prefixed with `/api/v1` and require auth unless otherwise noted.

### Research

- `POST /research`
  - Starts a new research job.
  - Body (`ResearchRequest`):
    ```json
    {
      "query": "How do Temporal, Groq, and Gemini compare for building research agents?",
      "max_cost": 100.0,
      "max_steps": 50,
      "max_runtime_minutes": 60
    }
    ```
  - Response:
    ```json
    {
      "job_id": "UUID",
      "status": "running"
    }
    ```

### Jobs

- `GET /jobs`
  - List jobs for the current user (from Postgres), including status and timestamps.

- `GET /jobs/{job_id}`
  - Get job status, current state, and metrics.
  - If the workflow is no longer queryable, falls back to Temporal `describe()` + DB state.

- `GET /jobs/{job_id}/state`
  - Raw state via Temporal query (minimal handling when workflow is failed).

- `GET /jobs/{job_id}/state/history`
  - Full state history from the `state_history` table.

- `GET /jobs/{job_id}/trace`
  - Execution trace (list of agent steps with inputs, outputs, durations).

- `GET /jobs/{job_id}/audit`
  - Audit log entries, including security flags per step.

- `POST /jobs/{job_id}/stop`
  - Cancel a running job (verifies user owns the job).

- `DELETE /jobs/{job_id}`
  - Delete a job and its associated data; attempts to cancel the workflow first.

### Streaming

- `GET /streaming/jobs/{job_id}/stream`
  - Server-Sent Events (SSE) stream of job updates.
  - Emits events of types:
    - `state`, `metrics` – initial snapshot.
    - `state_update`, `metrics_update` – when step count changes.
    - `complete` – when job finishes.
    - `error` – when queries fail or workflow is unreachable.

### Reports

- `GET /reports`
  - List completed reports for the current user (via Job rows with `status="completed"`).

- `GET /reports/{report_id}`
  - Fetch report content + citations by job UUID or legacy report id.
  - Attempts to use DB `state_history` first; falls back to Temporal query.

- `GET /reports/{report_id}/pdf`
  - Download a PDF generated for the given report/job if it exists in `PDF_OUTPUT_DIR`.

---

## Troubleshooting

### “Job appears stuck” (state not updating)

Job state you see via the API or dashboard (e.g. `step_count: 1`, `current_agent: "planner"`) is the **last completed** step. The next activity (e.g. `search`) may still be **running** or **retrying** – state only updates once that activity finishes.

To debug:

1. **Worker Logs**
   - Terminal where you run `python -m src.workflows.worker`.
   - Look for:
     - `Executing agent: search (job_id=...)`
     - `Completed agent: search in X.Xs`
     - `Agent activity failed: search ...` with a traceback.
   - If you don’t see new `Executing agent` lines for a long time:
     - Check that Temporal is healthy.
     - Ensure the worker is connected to the correct task queue.

2. **Typical causes when stuck after `planner`**
   - **Search activity** performs multiple web searches (main query + up to 3 subtasks).
   - Slow or failing `SERPAPI_KEY` / `TAVILY_API_KEY`:
     - Long waits or repeated retries (up to 3 attempts per activity).
   - Missing or invalid search API key:
     - Worker logs will show something like:
       - `Agent activity failed: search ... ValueError: Either SERPAPI_KEY or TAVILY_API_KEY must be set...`

3. **Temporal Web UI**
   - Available at `http://localhost:8080` once Docker stack is up.
   - Navigate to **Workflows**, filter by the workflow ID (the `job_id` from the API).
   - Inspect **Event History**, activities, and failures to see why a run might be stuck.

4. **Job Status API**
   - `GET /api/v1/jobs/{job_id}`:
     - `status: "running"` while the workflow is active.
     - `status: "completed"` when the workflow finishes successfully.
     - `status: "failed"` when workflow fails; you may also see:
       - `state._error`
       - `metrics.error`

### Gemini 429 / Rate Limits during RAG

Embeddings use the Gemini API via `GeminiEmbeddingProvider`, which:

- Implements rolling windows for **RPM**, **TPM**, and **RPD**.
- Uses conservative defaults to stay under free-tier / default quotas.

To tune behavior, adjust in `.env`:

- `GEMINI_EMBED_RPM_LIMIT` – requests per minute (default `50`).
- `GEMINI_EMBED_MIN_INTERVAL_SECONDS` – minimum seconds between calls (default `1.2`).
- `GEMINI_EMBED_RPD_LIMIT` – requests per 24h (default `850`).
- `GEMINI_EMBED_TPM_LIMIT` – tokens per minute (default `15000`; hard cap `30000`).
- `GEMINI_EMBED_BATCH_SIZE` – number of texts per batch (default `5`).
- `GEMINI_EMBED_429_MAX_RETRIES` – retries on HTTP 429 before failing (default `3`).

If you still hit limits:

- Reduce RPM / TPM limits in your environment.
- Increase retry count slightly and/or increase `GEMINI_EMBED_MIN_INTERVAL_SECONDS`.

---

## Future Improvements

These are genuine enhancements that go beyond the current scope:

- **Redis-Backed Embedder Cache** — The current in-memory embedding cache works for single-worker deployments. For horizontal scaling, replace with a Redis cache keyed by content hash.
- **Granular Guardrail Configuration** — Separate `max_agent_steps` from `max_total_activities`; consider dynamic step caps based on remaining cost budget.
- **Failure Cleanup** — On workflow failure, mark the job as failed and store the error. Optionally clean partial vectors for the failed job.
- **Embedding Cost Tracking** — Both Groq and Gemini are currently on free tiers, so dollar cost is correctly reported as zero. When switching to paid tiers, plug in per-token pricing for chat and embedding calls separately.
- **Semantic Chunking** — The chunking layer currently supports recursive-character and sentence strategies. An embedding-similarity-based merge strategy could improve retrieval quality for long documents.

---

## License

MIT

