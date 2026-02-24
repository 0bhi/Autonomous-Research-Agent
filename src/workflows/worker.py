"""Temporal worker"""

import asyncio
import logging
import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env so activities (e.g. OpenAI) get OPENAI_API_KEY and other vars
_project_root = Path(__file__).resolve().parents[2]
load_dotenv(_project_root / ".env")
load_dotenv(_project_root / "webapp" / ".env.local", override=True)

# Configure logging so activity logs (Executing agent / Completed agent) appear in terminal
from src.observability.logging import setup_logging
setup_logging(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format_type=os.getenv("LOG_FORMAT", "text"),
)
logger = logging.getLogger(__name__)

from temporalio.client import Client
from temporalio.worker import Worker
from temporalio.worker.workflow_sandbox import (
    SandboxedWorkflowRunner,
    SandboxRestrictions,
)

from .research_workflow import ResearchWorkflow
from . import activities

# Workflow sandbox must not load activity code (agents, httpx, etc.). Mark activities
# as passthrough so "from . import activities" in the workflow uses the real module.
_workflow_runner = SandboxedWorkflowRunner(
    restrictions=SandboxRestrictions.default.with_passthrough_modules(
        "src.workflows.activities"
    )
)


async def main():
    """Run Temporal worker"""
    logger.info("Worker starting (task_queue=research-queue)")
    # Connect to Temporal
    client = await Client.connect(
        target_host=os.getenv("TEMPORAL_HOST", "localhost:7233"),
        namespace=os.getenv("TEMPORAL_NAMESPACE", "default"),
    )

    # Create worker
    worker = Worker(
        client,
        task_queue="research-queue",
        workflows=[ResearchWorkflow],
        workflow_runner=_workflow_runner,
        activities=[
            activities.execute_agent_activity,
            activities.validate_agent_output,
            activities.self_heal_agent_output,
            activities.score_retrieval_quality,
            activities.re_search_activity,
            activities.save_state_snapshot,
            activities.record_execution_trace,
            activities.log_audit_entry,
            activities.update_job_status,
            activities.record_job_cost,
            activities.generate_pdf,
        ],
    )

    # Run worker
    await worker.run()


if __name__ == "__main__":
    asyncio.run(main())

