"""Integration tests for workflows"""

import pytest
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

from src.workflows.research_workflow import ResearchWorkflow
from src.workflows import activities


@pytest.mark.integration
@pytest.mark.asyncio
async def test_research_workflow():
    """Test research workflow (requires network for Temporal test server)."""
    try:
        env = await WorkflowEnvironment.start_time_skipping()
    except RuntimeError as e:
        if "Failed starting test server" in str(e) or "error sending request" in str(e):
            pytest.skip("Temporal test server unavailable (network or download failed)")
        raise
    async with env:
        async with Worker(
            env.client,
            task_queue="test-queue",
            workflows=[ResearchWorkflow],
            activities=[
                activities.execute_agent_activity,
                activities.validate_agent_output,
                activities.save_state_snapshot,
            ],
        ):
            # Start workflow (multi-param form: use args=)
            handle = await env.client.start_workflow(
                ResearchWorkflow.run,
                args=[
                    "Test query",
                    "test-user",
                    10.0,
                    5,
                    5,
                ],
                id="test-workflow",
                task_queue="test-queue",
            )

            # Query state
            state = await handle.query(ResearchWorkflow.get_current_state)
            assert state is not None

            # Query metrics
            metrics = await handle.query(ResearchWorkflow.get_metrics)
            assert metrics is not None

