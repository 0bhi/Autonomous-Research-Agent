"""Job endpoints"""

import uuid as uuid_module

from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from sqlalchemy import select
from temporalio.client import Client
from temporalio.client import WorkflowExecutionStatus

from src.persistence.state_history import get_state_history
from src.persistence.execution_trace import get_execution_trace
from src.persistence.audit_log import get_audit_log
from src.database.session import get_db
from src.database.models import User, Job
from src.workflows.research_workflow import ResearchWorkflow
from src.api.middleware.auth import get_current_user

router = APIRouter()


class JobStatusResponse(BaseModel):
    """Job status response"""
    job_id: str
    status: str
    state: dict


async def get_temporal_client() -> Client:
    """Get Temporal client"""
    import os
    from temporalio.client import Client

    return await Client.connect(
        target_host=os.getenv("TEMPORAL_HOST", "localhost:7233"),
        namespace=os.getenv("TEMPORAL_NAMESPACE", "default"),
    )


def _status_from_describe(exec_status: WorkflowExecutionStatus | None) -> str:
    """Map Temporal execution status to API status."""
    if exec_status is None:
        return "unknown"
    if exec_status == WorkflowExecutionStatus.RUNNING:
        return "running"
    if exec_status == WorkflowExecutionStatus.COMPLETED:
        return "completed"
    return "failed"


@router.get("/jobs")
async def list_jobs(
    user: User = Depends(get_current_user),
    db=Depends(get_db),
):
    """List all research jobs for the current user (from DB; job_id is workflow_id)."""
    result = await db.execute(
        select(Job).where(Job.user_id == user.id).order_by(Job.created_at.desc()).limit(100)
    )
    rows = result.scalars().all()
    jobs = [
        {
            "job_id": str(j.id),
            "status": j.status,
            "start_time": j.created_at.isoformat() if j.created_at else None,
            "close_time": j.updated_at.isoformat() if (j.status in ("completed", "failed", "cancelled") and j.updated_at) else None,
        }
        for j in rows
    ]
    return {"jobs": jobs}


@router.get("/jobs/{job_id}")
async def get_job_status(
    job_id: str,
    client: Client = Depends(get_temporal_client),
    user: User = Depends(get_current_user),
    db=Depends(get_db),
):
    """Get job status. Returns 200 with status 'failed' when workflow is in a failed state (query not possible).
    When Temporal query fails (e.g. workflow completed), state is loaded from DB state_history so report is available."""
    handle = client.get_workflow_handle(job_id)

    try:
        state = await handle.query(ResearchWorkflow.get_current_state)
        metrics = await handle.query(ResearchWorkflow.get_metrics)
        status = "running" if not metrics.get("is_complete") else "completed"
        return {
            "job_id": job_id,
            "status": status,
            "state": state,
            "metrics": metrics,
        }
    except Exception as query_err:
        # Query can fail when workflow completed/failed (no run to query). Use describe() and try DB state.
        try:
            desc = await handle.describe()
            api_status = _status_from_describe(desc.status)
            metrics = {
                "is_complete": api_status != "running",
                "current_step": 0,
                "max_steps": 0,
                "total_cost": 0,
                "total_tokens": 0,
                "elapsed_time": 0,
                "error": str(query_err),
            }
            state = {"_error": str(query_err), "query_unavailable": True}

            # For completed/failed jobs, load latest state from DB so Report tab and PDF download work
            job = await _get_job_for_user(db, job_id, user)
            if job is not None:
                try:
                    history = await get_state_history(db, job_id, limit=1)
                    if history and history[0].get("state"):
                        state = dict(history[0]["state"])
                        if state.get("report"):
                            state["report_id"] = job_id
                        # Prefer metrics from last snapshot if present
                        if state.get("step_count") is not None:
                            metrics["current_step"] = state.get("step_count", 0)
                        if state.get("cost") is not None:
                            metrics["total_cost"] = state.get("cost", 0)
                except Exception:
                    pass

            return {
                "job_id": job_id,
                "status": api_status,
                "state": state,
                "metrics": metrics,
            }
        except Exception as describe_err:
            raise HTTPException(status_code=404, detail=f"Job not found: {describe_err}")


@router.get("/jobs/{job_id}/state")
async def get_job_state(
    job_id: str,
    client: Client = Depends(get_temporal_client),
):
    """Get current state via Temporal query. Returns minimal state when workflow is failed."""
    handle = client.get_workflow_handle(job_id)
    try:
        return await handle.query(ResearchWorkflow.get_current_state)
    except Exception as e:
        try:
            await handle.describe()
            return {"_error": str(e), "query_unavailable": True}
        except Exception:
            raise HTTPException(status_code=404, detail=str(e))


def _is_valid_uuid(value: str) -> bool:
    """Return True if value is a valid UUID (used for DB lookups by jobs.id)."""
    try:
        uuid_module.UUID(value)
        return True
    except (ValueError, TypeError):
        return False


async def _get_job_for_user(db, job_id: str, user: User) -> Job | None:
    """Return Job if job_id is valid UUID and belongs to user, else None."""
    if not _is_valid_uuid(job_id):
        return None
    result = await db.execute(select(Job).where(Job.id == uuid_module.UUID(job_id), Job.user_id == user.id))
    return result.scalar_one_or_none()


@router.post("/jobs/{job_id}/stop")
async def stop_job(
    job_id: str,
    user: User = Depends(get_current_user),
    db=Depends(get_db),
    client: Client = Depends(get_temporal_client),
):
    """Cancel a running job. Verifies ownership via DB; cancels Temporal workflow and sets status to cancelled."""
    job = await _get_job_for_user(db, job_id, user)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    try:
        handle = client.get_workflow_handle(job_id)
        await handle.cancel()
    except Exception as e:
        # Workflow may already be completed/failed/cancelled
        if "not found" in str(e).lower() or "canceled" in str(e).lower():
            pass
        else:
            raise HTTPException(status_code=500, detail=str(e))
    job.status = "cancelled"
    await db.commit()
    await db.refresh(job)
    return {"job_id": job_id, "status": "cancelled"}


@router.delete("/jobs/{job_id}")
async def delete_job(
    job_id: str,
    user: User = Depends(get_current_user),
    db=Depends(get_db),
    client: Client = Depends(get_temporal_client),
):
    """Delete a job. Cancels workflow if running, then deletes the job record and related data."""
    job = await _get_job_for_user(db, job_id, user)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    try:
        handle = client.get_workflow_handle(job_id)
        await handle.cancel()
    except Exception:
        # Ignore: workflow may not exist or already finished
        pass
    await db.delete(job)
    await db.commit()
    return {"job_id": job_id, "deleted": True}


@router.get("/jobs/{job_id}/state/history")
async def get_state_history_endpoint(
    job_id: str,
    db=Depends(get_db),
):
    """Get state history from database. Returns empty history when job_id is not a DB UUID."""
    if not _is_valid_uuid(job_id):
        return {"job_id": job_id, "history": []}
    try:
        history = await get_state_history(db, job_id)
        return {"job_id": job_id, "history": history}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/jobs/{job_id}/trace")
async def get_execution_trace_endpoint(
    job_id: str,
    db=Depends(get_db),
):
    """Get execution trace from database. Returns empty trace when job_id is not a DB UUID."""
    if not _is_valid_uuid(job_id):
        return {"job_id": job_id, "trace": []}
    try:
        trace = await get_execution_trace(db, job_id)
        return {"job_id": job_id, "trace": trace}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/jobs/{job_id}/audit")
async def get_audit_log_endpoint(
    job_id: str,
    db=Depends(get_db),
):
    """Get audit log from database. Returns empty log when job_id is not a DB UUID."""
    if not _is_valid_uuid(job_id):
        return {"job_id": job_id, "audit_log": []}
    try:
        audit_log = await get_audit_log(db, job_id)
        return {"job_id": job_id, "audit_log": audit_log}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/jobs/{job_id}/metrics")
async def get_job_metrics(
    job_id: str,
    client: Client = Depends(get_temporal_client),
):
    """Get workflow metrics via Temporal query. Returns minimal metrics when workflow is failed."""
    handle = client.get_workflow_handle(job_id)
    try:
        return await handle.query(ResearchWorkflow.get_metrics)
    except Exception as e:
        try:
            desc = await handle.describe()
            return {
                "is_complete": desc.status != WorkflowExecutionStatus.RUNNING,
                "current_step": 0,
                "max_steps": 0,
                "total_cost": 0,
                "total_tokens": 0,
                "elapsed_time": 0,
                "error": str(e),
            }
        except Exception:
            raise HTTPException(status_code=404, detail=str(e))

