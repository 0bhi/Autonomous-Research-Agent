"""Research endpoints"""

from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from typing import Optional
from temporalio.client import Client
from sqlalchemy.ext.asyncio import AsyncSession

from src.workflows.research_workflow import ResearchWorkflow
from src.api.middleware.auth import get_current_user
from src.database.models import User, Job
from src.database.session import get_db

router = APIRouter()


class ResearchRequest(BaseModel):
    """Research request"""
    query: str
    max_cost: Optional[float] = 100.0
    max_steps: Optional[int] = 50
    max_runtime_minutes: Optional[int] = 60


class ResearchResponse(BaseModel):
    """Research response"""
    job_id: str
    status: str


async def get_temporal_client() -> Client:
    """Get Temporal client"""
    import os
    from temporalio.client import Client

    return await Client.connect(
        target_host=os.getenv("TEMPORAL_HOST", "localhost:7233"),
        namespace=os.getenv("TEMPORAL_NAMESPACE", "default"),
    )


@router.post("/research", response_model=ResearchResponse, response_model_exclude_none=True)
async def submit_research(
    request: ResearchRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    client: Client = Depends(get_temporal_client),
) -> ResearchResponse:
    """Submit research query"""
    from src.services.usage_limits import UsageLimitsService

    # Check usage limits
    usage_service = UsageLimitsService()
    can_query, error = await usage_service.check_queries_per_day(db, str(user.id))
    if not can_query:
        raise HTTPException(status_code=429, detail=error)

    try:
        # Create job record first so we have a UUID for workflow_id and persistence
        job = Job(
            user_id=user.id,
            query=request.query,
            status="running",
        )
        db.add(job)
        await db.commit()
        await db.refresh(job)

        workflow_id = str(job.id)

        await client.start_workflow(
            ResearchWorkflow.run,
            args=[
                request.query,
                str(user.id),
                request.max_cost,
                request.max_steps,
                request.max_runtime_minutes,
            ],
            id=workflow_id,
            task_queue="research-queue",
        )

        return ResearchResponse(job_id=workflow_id, status="running")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

