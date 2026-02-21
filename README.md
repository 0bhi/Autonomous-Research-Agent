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
- **OpenAI** - LLM provider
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

## License

MIT

