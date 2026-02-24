"""Usage limits service"""

from typing import Optional
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from datetime import datetime, timedelta
from src.database.models import User, Job


class UsageLimitsService:
    """Service for managing usage limits"""

    async def check_queries_per_day(
        self, db: AsyncSession, user_id: str
    ) -> tuple[bool, Optional[str]]:
        """Check if user has queries remaining for today"""
        # Get user
        result = await db.execute(select(User).where(User.id == user_id))
        user = result.scalar_one_or_none()

        if not user:
            return False, "User not found"

        # Count queries today
        today_start = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
        result = await db.execute(
            select(func.count(Job.id))
            .where(Job.user_id == user_id)
            .where(Job.created_at >= today_start)
        )
        queries_today = result.scalar_one()

        if queries_today >= user.queries_per_day:
            return False, f"Daily query limit reached ({queries_today}/{user.queries_per_day})"

        return True, None

    async def check_tokens_per_month(
        self, db: AsyncSession, user_id: str, tokens_to_use: int
    ) -> tuple[bool, Optional[str]]:
        """Check if user has tokens remaining for this month"""
        from src.database.models import CostTracking

        # Get user
        result = await db.execute(select(User).where(User.id == user_id))
        user = result.scalar_one_or_none()

        if not user:
            return False, "User not found"

        # Count tokens this month
        month_start = datetime.utcnow().replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        result = await db.execute(
            select(func.sum(CostTracking.tokens))
            .where(CostTracking.user_id == user_id)
            .where(CostTracking.timestamp >= month_start)
        )
        tokens_this_month = result.scalar_one() or 0

        if tokens_this_month + tokens_to_use > user.tokens_per_month:
            return False, f"Monthly token limit would be exceeded ({tokens_this_month + tokens_to_use}/{user.tokens_per_month})"

        return True, None

    async def get_usage_stats(self, db: AsyncSession, user_id: str) -> dict:
        """Get usage statistics for user"""
        from src.database.models import CostTracking

        # Get user
        result = await db.execute(select(User).where(User.id == user_id))
        user = result.scalar_one_or_none()

        if not user:
            return {}

        # Queries today
        today_start = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
        result = await db.execute(
            select(func.count(Job.id))
            .where(Job.user_id == user_id)
            .where(Job.created_at >= today_start)
        )
        queries_today = result.scalar_one()

        # Tokens this month
        month_start = datetime.utcnow().replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        result = await db.execute(
            select(func.sum(CostTracking.tokens))
            .where(CostTracking.user_id == user_id)
            .where(CostTracking.timestamp >= month_start)
        )
        tokens_this_month = result.scalar_one() or 0

        # Frontend expects queries_limit/tokens_limit; keep *_limit aliases for backward compat
        return {
            "queries_today": int(queries_today or 0),
            "queries_limit": int(user.queries_per_day or 0),
            "tokens_this_month": int(tokens_this_month or 0),
            "tokens_limit": int(user.tokens_per_month or 0),
            # legacy keys
            "queries_per_day_limit": int(user.queries_per_day or 0),
            "tokens_per_month_limit": int(user.tokens_per_month or 0),
        }

