"""State history persistence (external)"""

from typing import List, Optional, Dict, Any, Union
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from datetime import datetime
import json
import uuid

from src.database.models import StateHistory
from src.orchestration.state import ResearchState


async def save_state_snapshot(
    db: AsyncSession, job_id: str, state: ResearchState | Dict[str, Any], version: int
) -> StateHistory:
    """Save state snapshot to database"""
    # Handle both ResearchState object and dict
    if isinstance(state, dict):
        state_json = state
    else:
        state_json = state.model_dump()

    state_snapshot = StateHistory(
        id=uuid.uuid4(),
        job_id=uuid.UUID(job_id),
        version=version,
        state_snapshot_json=state_json,
        timestamp=datetime.utcnow(),
    )
    db.add(state_snapshot)
    await db.commit()
    await db.refresh(state_snapshot)
    return state_snapshot


async def get_state_history(
    db: AsyncSession, job_id: str, limit: Optional[int] = None
) -> List[Dict[str, Any]]:
    """Get state history for a job"""
    query = (
        select(StateHistory)
        .where(StateHistory.job_id == uuid.UUID(job_id))
        .order_by(StateHistory.version.desc())
    )
    if limit:
        query = query.limit(limit)

    result = await db.execute(query)
    snapshots = result.scalars().all()

    return [
        {
            "id": str(snapshot.id),
            "version": snapshot.version,
            "state": snapshot.state_snapshot_json,
            "timestamp": snapshot.timestamp.isoformat(),
        }
        for snapshot in snapshots
    ]


async def get_state_at_version(
    db: AsyncSession, job_id: str, version: int
) -> Optional[Dict[str, Any]]:
    """Get state at specific version"""
    query = select(StateHistory).where(
        StateHistory.job_id == uuid.UUID(job_id),
        StateHistory.version == version,
    )
    result = await db.execute(query)
    snapshot = result.scalar_one_or_none()

    if snapshot:
        return {
            "id": str(snapshot.id),
            "version": snapshot.version,
            "state": snapshot.state_snapshot_json,
            "timestamp": snapshot.timestamp.isoformat(),
        }
    return None

