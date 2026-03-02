"""FastAPI application"""

from pathlib import Path

from dotenv import load_dotenv

# Load .env from project root, then webapp/.env.local so NEXTAUTH_SECRET matches Next.js
_project_root = Path(__file__).resolve().parent.parent.parent
load_dotenv(_project_root / ".env")
load_dotenv(_project_root / "webapp" / ".env.local", override=True)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import os

from src.api.routes import research, jobs, users, reports, streaming, dev
from src.api.middleware.rate_limit import RateLimitMiddleware
from src.observability.tracing import setup_tracing
from src.observability.metrics import setup_metrics
from src.observability.logging import setup_logging


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager"""
    # Startup
    # Setup observability
    log_level = os.getenv("LOG_LEVEL", "INFO")
    log_format = os.getenv("LOG_FORMAT", "json")
    setup_logging(level=log_level, format_type=log_format)

    setup_tracing()
    setup_metrics()

    yield
    # Shutdown


app = FastAPI(
    title="Autonomous Research Agent API",
    description="Multi-agent research system with RAG and Temporal workflows",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS – allow local dev frontends
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global rate limiting (per-client IP, per minute)
rate_limit_rpm = int(os.getenv("RATE_LIMIT_REQUESTS_PER_MINUTE", "60"))
if rate_limit_rpm > 0:
    app.add_middleware(RateLimitMiddleware, requests_per_minute=rate_limit_rpm)

# Include routers
app.include_router(research.router, prefix="/api/v1", tags=["research"])
app.include_router(jobs.router, prefix="/api/v1", tags=["jobs"])
app.include_router(streaming.router, prefix="/api/v1", tags=["streaming"])
app.include_router(users.router, prefix="/api/v1", tags=["users"])
app.include_router(reports.router, prefix="/api/v1", tags=["reports"])
app.include_router(dev.router, prefix="/api/v1/dev", tags=["dev"])


@app.get("/health")
async def health():
    """Health check endpoint"""
    return {"status": "healthy"}

