"""Prometheus metrics"""

from prometheus_client import Counter, Histogram, Gauge, start_http_server
import os

# Metrics
research_requests_total = Counter(
    "research_requests_total",
    "Total number of research requests",
    ["status"],
)

research_duration_seconds = Histogram(
    "research_duration_seconds",
    "Research request duration in seconds",
    buckets=[1, 5, 10, 30, 60, 120, 300],
)

agent_executions_total = Counter(
    "agent_executions_total",
    "Total number of agent executions",
    ["agent_name", "status"],
)

agent_duration_seconds = Histogram(
    "agent_duration_seconds",
    "Agent execution duration in seconds",
    ["agent_name"],
)

llm_requests_total = Counter(
    "llm_requests_total",
    "Total number of LLM requests",
    ["provider", "model", "status"],
)

llm_tokens_total = Counter(
    "llm_tokens_total",
    "Total number of LLM tokens",
    ["provider", "model", "type"],
)

llm_cost_total = Counter(
    "llm_cost_total",
    "Total LLM cost",
    ["provider", "model"],
)

active_workflows = Gauge(
    "active_workflows",
    "Number of active workflows",
)

workflow_steps_total = Counter(
    "workflow_steps_total",
    "Total number of workflow steps",
    ["workflow_type"],
)


def setup_metrics(port: int = None):
    """Setup Prometheus metrics server (use 9090 by default to avoid conflicting with API on 8000)."""
    if port is None:
        port = int(os.getenv("PROMETHEUS_PORT", "9090"))

    start_http_server(port)
    return port

