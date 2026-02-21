"""Execution trace persistence (external)"""

from typing import List, Optional, Dict, Any
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from datetime import datetime, timezone
import uuid

from src.database.models import ExecutionTrace


class AgentStep:
    """Agent step model for trace recording"""
    def __init__(
        self,
        step_id: str,
        agent_name: str,
        input_data: Dict[str, Any],
        output_data: Dict[str, Any],
        timestamp: datetime,
        duration: float,
        status: str,  # success, failure, partial
    ):
        self.step_id = step_id
        self.agent_name = agent_name
        self.input_data = input_data
        self.output_data = output_data
        self.timestamp = timestamp
        self.duration = duration
        self.status = status

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "step_id": self.step_id,
            "agent_name": self.agent_name,
            "input": self.input_data,
            "output": self.output_data,
            "timestamp": self.timestamp.isoformat(),
            "duration": self.duration,
            "status": self.status,
        }


def _naive_utc(dt: datetime) -> datetime:
    """Return naive UTC datetime for DB (TIMESTAMP WITHOUT TIME ZONE)."""
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


async def record_agent_step(
    db: AsyncSession, job_id: str, step: AgentStep
) -> ExecutionTrace:
    """Record agent step to database"""
    trace = ExecutionTrace(
        id=uuid.uuid4(),
        job_id=uuid.UUID(job_id),
        step_id=step.step_id,
        agent_name=step.agent_name,
        input_json=step.input_data,
        output_json=step.output_data,
        timestamp=_naive_utc(step.timestamp),
        duration=step.duration,
        status=step.status,
    )
    db.add(trace)
    await db.commit()
    await db.refresh(trace)
    return trace


async def get_execution_trace(
    db: AsyncSession, job_id: str, limit: Optional[int] = None
) -> List[Dict[str, Any]]:
    """Get execution trace for a job"""
    query = (
        select(ExecutionTrace)
        .where(ExecutionTrace.job_id == uuid.UUID(job_id))
        .order_by(ExecutionTrace.timestamp.asc())
    )
    if limit:
        query = query.limit(limit)

    result = await db.execute(query)
    traces = result.scalars().all()

    return [
        {
            "id": str(trace.id),
            "step_id": trace.step_id,
            "agent_name": trace.agent_name,
            "input": trace.input_json,
            "output": trace.output_json,
            "timestamp": trace.timestamp.isoformat(),
            "duration": trace.duration,
            "status": trace.status,
        }
        for trace in traces
    ]


async def get_steps_by_agent(
    db: AsyncSession, job_id: str, agent_name: str
) -> List[Dict[str, Any]]:
    """Get execution steps for a specific agent"""
    query = select(ExecutionTrace).where(
        ExecutionTrace.job_id == uuid.UUID(job_id),
        ExecutionTrace.agent_name == agent_name,
    ).order_by(ExecutionTrace.timestamp.asc())

    result = await db.execute(query)
    traces = result.scalars().all()

    return [
        {
            "id": str(trace.id),
            "step_id": trace.step_id,
            "agent_name": trace.agent_name,
            "input": trace.input_json,
            "output": trace.output_json,
            "timestamp": trace.timestamp.isoformat(),
            "duration": trace.duration,
            "status": trace.status,
        }
        for trace in traces
    ]

