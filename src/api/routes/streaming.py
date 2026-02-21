"""SSE streaming endpoints"""

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from temporalio.client import Client
from temporalio.client import WorkflowExecutionStatus
import asyncio
import json
from typing import AsyncGenerator

from src.workflows.research_workflow import ResearchWorkflow

router = APIRouter()


async def get_temporal_client() -> Client:
    """Get Temporal client"""
    import os
    from temporalio.client import Client

    return await Client.connect(
        target_host=os.getenv("TEMPORAL_HOST", "localhost:7233"),
        namespace=os.getenv("TEMPORAL_NAMESPACE", "default"),
    )


async def stream_job_updates(
    job_id: str, client: Client
) -> AsyncGenerator[str, None]:
    """Stream job updates via SSE. Sends one event and exits when workflow is failed (query not possible)."""
    try:
        handle = client.get_workflow_handle(job_id)

        try:
            state = await handle.query(ResearchWorkflow.get_current_state)
            metrics = await handle.query(ResearchWorkflow.get_metrics)
        except Exception as query_err:
            # Workflow may be in failed state; send describe-based payload and close
            try:
                desc = await handle.describe()
                status = "failed" if desc.status != WorkflowExecutionStatus.RUNNING else "running"
                state = {"_error": str(query_err), "query_unavailable": True}
                metrics = {
                    "is_complete": status != "running",
                    "current_step": 0,
                    "max_steps": 0,
                    "total_cost": 0,
                    "total_tokens": 0,
                    "elapsed_time": 0,
                    "error": str(query_err),
                }
                yield f"data: {json.dumps({'type': 'state', 'data': state})}\n\n"
                yield f"data: {json.dumps({'type': 'metrics', 'data': metrics})}\n\n"
                yield f"data: {json.dumps({'type': 'complete', 'data': state})}\n\n"
            except Exception:
                yield f"data: {json.dumps({'type': 'error', 'error': str(query_err)})}\n\n"
            return

        yield f"data: {json.dumps({'type': 'state', 'data': state})}\n\n"
        yield f"data: {json.dumps({'type': 'metrics', 'data': metrics})}\n\n"

        last_step_count = metrics.get("current_step", 0)
        while True:
            await asyncio.sleep(1)

            try:
                current_state = await handle.query(ResearchWorkflow.get_current_state)
                current_metrics = await handle.query(ResearchWorkflow.get_metrics)

                current_step_count = current_metrics.get("current_step", 0)
                if current_step_count != last_step_count:
                    yield f"data: {json.dumps({'type': 'state_update', 'data': current_state})}\n\n"
                    yield f"data: {json.dumps({'type': 'metrics_update', 'data': current_metrics})}\n\n"
                    last_step_count = current_step_count

                if current_metrics.get("is_complete", False):
                    yield f"data: {json.dumps({'type': 'complete', 'data': current_state})}\n\n"
                    break

            except Exception as e:
                yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"
                break

    except Exception as e:
        yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"


@router.get("/jobs/{job_id}/stream")
async def stream_job_progress(
    job_id: str, client: Client = Depends(get_temporal_client)
):
    """Stream job progress via SSE"""
    return StreamingResponse(
        stream_job_updates(job_id, client),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

