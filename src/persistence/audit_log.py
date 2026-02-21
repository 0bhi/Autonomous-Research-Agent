"""Audit log persistence (external)"""

from typing import List, Optional, Dict, Any
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, and_
from datetime import datetime
import uuid

from src.database.models import AuditLog


async def log_audit_entry(
    db: AsyncSession,
    job_id: str,
    step_id: Optional[str],
    action: str,
    details: Dict[str, Any],
    security_flags: Optional[List[Dict[str, Any]]] = None,
) -> AuditLog:
    """Log audit entry to database"""
    audit_entry = AuditLog(
        id=uuid.uuid4(),
        job_id=uuid.UUID(job_id),
        step_id=step_id,
        action=action,
        details_json=details,
        security_flags=security_flags,
        timestamp=datetime.utcnow(),
    )
    db.add(audit_entry)
    await db.commit()
    await db.refresh(audit_entry)
    return audit_entry


async def get_audit_log(
    db: AsyncSession,
    job_id: str,
    action: Optional[str] = None,
    step_id: Optional[str] = None,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Get audit log entries with optional filters"""
    query = select(AuditLog).where(AuditLog.job_id == uuid.UUID(job_id))

    if action:
        query = query.where(AuditLog.action == action)
    if step_id:
        query = query.where(AuditLog.step_id == step_id)

    query = query.order_by(AuditLog.timestamp.desc())

    if limit:
        query = query.limit(limit)

    result = await db.execute(query)
    entries = result.scalars().all()

    return [
        {
            "id": str(entry.id),
            "job_id": str(entry.job_id),
            "step_id": entry.step_id,
            "action": entry.action,
            "details": entry.details_json,
            "security_flags": entry.security_flags,
            "timestamp": entry.timestamp.isoformat(),
        }
        for entry in entries
    ]

