"""Cost tracking service"""

from typing import Optional
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from datetime import datetime, timedelta
from src.database.models import CostTracking, User, Job
import uuid


class CostTracker:
    """Service for tracking costs"""

    async def record_cost(
        self,
        db: AsyncSession,
        user_id: str,
        job_id: Optional[str],
        provider: str,
        tokens: int,
        cost: float,
    ) -> CostTracking:
        """Record cost for a request"""
        cost_entry = CostTracking(
            id=uuid.uuid4(),
            user_id=uuid.UUID(user_id),
            job_id=uuid.UUID(job_id) if job_id else None,
            provider=provider,
            tokens=tokens,
            cost=cost,
            timestamp=datetime.utcnow(),
        )

        db.add(cost_entry)
        await db.commit()
        await db.refresh(cost_entry)

        return cost_entry

    async def get_user_costs(
        self,
        db: AsyncSession,
        user_id: str,
        days: int = 30,
    ) -> dict:
        """Get cost breakdown for user"""
        start_date = datetime.utcnow() - timedelta(days=days)

        # Total cost
        result = await db.execute(
            select(func.sum(CostTracking.cost))
            .where(CostTracking.user_id == user_id)
            .where(CostTracking.timestamp >= start_date)
        )
        total_cost = float(result.scalar_one() or 0)

        # By provider
        result = await db.execute(
            select(
                CostTracking.provider,
                func.sum(CostTracking.cost).label("total_cost"),
                func.sum(CostTracking.tokens).label("total_tokens"),
            )
            .where(CostTracking.user_id == user_id)
            .where(CostTracking.timestamp >= start_date)
            .group_by(CostTracking.provider)
        )

        by_provider = [
            {
                "provider": row.provider,
                "total_cost": float(row.total_cost),
                "total_tokens": int(row.total_tokens),
            }
            for row in result.all()
        ]

        # By job
        result = await db.execute(
            select(
                CostTracking.job_id,
                func.sum(CostTracking.cost).label("total_cost"),
            )
            .where(CostTracking.user_id == user_id)
            .where(CostTracking.timestamp >= start_date)
            .group_by(CostTracking.job_id)
            .order_by(func.sum(CostTracking.cost).desc())
            .limit(10)
        )

        by_job = [
            {
                "job_id": str(row.job_id),
                "total_cost": float(row.total_cost),
            }
            for row in result.all()
        ]

        return {
            "total_cost": total_cost,
            "period_days": days,
            "by_provider": by_provider,
            "top_jobs": by_job,
        }

    async def get_job_costs(
        self, db: AsyncSession, job_id: str
    ) -> dict:
        """Get cost breakdown for a job"""
        result = await db.execute(
            select(
                CostTracking.provider,
                func.sum(CostTracking.cost).label("total_cost"),
                func.sum(CostTracking.tokens).label("total_tokens"),
            )
            .where(CostTracking.job_id == job_id)
            .group_by(CostTracking.provider)
        )

        by_provider = [
            {
                "provider": row.provider,
                "total_cost": float(row.total_cost),
                "total_tokens": int(row.total_tokens),
            }
            for row in result.all()
        ]

        # Total
        result = await db.execute(
            select(func.sum(CostTracking.cost))
            .where(CostTracking.job_id == job_id)
        )
        total_cost = float(result.scalar_one() or 0)

        return {
            "job_id": job_id,
            "total_cost": total_cost,
            "by_provider": by_provider,
        }

