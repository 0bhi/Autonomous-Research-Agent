"""User endpoints"""

import hashlib
import os
import secrets
import uuid

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, EmailStr
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func

from src.database.session import get_db
from src.database.models import User, ApiKey
from src.api.middleware.auth import get_current_user, API_KEY_LOOKUP_PREFIX_LEN
from src.services.usage_limits import UsageLimitsService
from src.services.cache import CacheService

router = APIRouter()

# Managed API key prefix; full key = ra_ + token_urlsafe(32)
API_KEY_PREFIX = "ra_"


class UserCreateRequest(BaseModel):
    """User creation request"""
    email: EmailStr
    queries_per_day: int = 20
    tokens_per_month: int = 1000000


class LoginRequest(BaseModel):
    """Login by email (no password - simple portfolio auth)"""
    email: EmailStr


class LoginResponse(BaseModel):
    """Login response - id/email for NextAuth; api_key kept for backward compat"""
    id: str
    email: str
    api_key: str  # kept for legacy clients; NextAuth does not use it


class UserResponse(BaseModel):
    """User response"""
    id: str
    email: str
    api_key: str
    queries_per_day: int
    tokens_per_month: int
    created_at: str


class ApiKeyListItem(BaseModel):
    """API key in list (masked)"""
    id: str
    name: str | None
    masked_display: str
    created_at: str


class ApiKeyCreateResponse(BaseModel):
    """Returned once when creating an API key; never stored in full again"""
    id: str
    name: str | None
    api_key: str
    masked_display: str
    created_at: str


class ApiKeyCreateRequest(BaseModel):
    """Optional name for the key"""
    name: str | None = None


def _normalize_email(email: str) -> str:
    """Canonical form for lookups and storage: lowercase, stripped."""
    return email.strip().lower()


@router.post("/users", response_model=UserResponse)
async def create_user(
    request: UserCreateRequest, db: AsyncSession = Depends(get_db)
):
    """Create user"""
    email = _normalize_email(request.email)
    # Check if user exists (case-insensitive lookup for existing data)
    result = await db.execute(select(User).where(func.lower(User.email) == email))
    existing_user = result.scalar_one_or_none()

    if existing_user:
        raise HTTPException(status_code=400, detail="User already exists")

    # Generate API key
    api_key = secrets.token_urlsafe(32)

    # Create user
    user = User(
        id=uuid.uuid4(),
        email=email,
        api_key=api_key,
        queries_per_day=request.queries_per_day,
        tokens_per_month=request.tokens_per_month,
    )

    db.add(user)
    await db.commit()
    await db.refresh(user)

    return UserResponse(
        id=str(user.id),
        email=user.email,
        api_key=user.api_key,
        queries_per_day=user.queries_per_day,
        tokens_per_month=user.tokens_per_month,
        created_at=user.created_at.isoformat(),
    )


@router.post("/users/login", response_model=LoginResponse)
async def login_by_email(
    request: LoginRequest, db: AsyncSession = Depends(get_db)
):
    """Log in with email. Returns api_key for client to store (user never sees it)."""
    email = _normalize_email(request.email)
    result = await db.execute(select(User).where(func.lower(User.email) == email))
    user = result.scalar_one_or_none()
    if not user:
        raise HTTPException(status_code=401, detail="No account with this email")
    return LoginResponse(id=str(user.id), email=user.email, api_key=user.api_key)


@router.get("/users/me/usage")
async def get_usage(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Get usage stats"""
    cache = CacheService()
    cache_key = f"user:usage:{user.id}"

    # Try cache first
    cached = await cache.get_json(cache_key)
    if cached is not None:
        return cached

    service = UsageLimitsService()
    stats = await service.get_usage_stats(db, str(user.id))

    # Cache for a short period to reduce DB load on dashboards
    ttl = int(os.getenv("USAGE_CACHE_TTL_SECONDS", "30"))
    if ttl > 0:
        await cache.set_json(cache_key, stats, ttl_seconds=ttl)

    return stats


@router.get("/users/me/costs")
async def get_costs(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Get cost breakdown"""
    from src.database.models import CostTracking
    from sqlalchemy import select, func
    from datetime import datetime, timedelta

    # Get costs for last 30 days
    thirty_days_ago = datetime.utcnow() - timedelta(days=30)

    result = await db.execute(
        select(
            CostTracking.provider,
            func.sum(CostTracking.cost).label("total_cost"),
            func.sum(CostTracking.tokens).label("total_tokens"),
            func.count(CostTracking.id).label("request_count"),
        )
        .where(CostTracking.user_id == user.id)
        .where(CostTracking.timestamp >= thirty_days_ago)
        .group_by(CostTracking.provider)
    )

    costs_by_provider = [
        {
            "provider": row.provider,
            "total_cost": float(row.total_cost),
            "total_tokens": int(row.total_tokens),
            "request_count": int(row.request_count),
        }
        for row in result.all()
    ]

    # Total cost
    result = await db.execute(
        select(func.sum(CostTracking.cost))
        .where(CostTracking.user_id == user.id)
        .where(CostTracking.timestamp >= thirty_days_ago)
    )
    total_cost = float(result.scalar_one() or 0)

    return {
        "total_cost_30_days": total_cost,
        "by_provider": costs_by_provider,
    }


def _generate_managed_api_key() -> tuple[str, str, str]:
    """Returns (full_key, key_lookup_prefix, key_hash)."""
    raw = secrets.token_urlsafe(32)
    full_key = f"{API_KEY_PREFIX}{raw}"
    prefix = full_key[:API_KEY_LOOKUP_PREFIX_LEN]
    key_hash = hashlib.sha256(full_key.encode()).hexdigest()
    return full_key, prefix, key_hash


def _mask_key(full_key: str) -> str:
    """Mask for display: ra_••••••••••••••••••••••••••••Ab12"""
    if len(full_key) <= 7:
        return "••••••••"
    return f"{full_key[:3]}{'•' * (len(full_key) - 7)}{full_key[-4:]}"


@router.get("/users/me/api-keys", response_model=list[ApiKeyListItem])
async def list_api_keys(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """List API keys for the current user (masked)."""
    result = await db.execute(
        select(ApiKey).where(ApiKey.user_id == user.id).order_by(ApiKey.created_at.desc())
    )
    keys = result.scalars().all()
    return [
        ApiKeyListItem(
            id=str(k.id),
            name=k.name,
            masked_display=_mask_key_from_stored(k.key_lookup_prefix, k.key_hash),
            created_at=k.created_at.isoformat(),
        )
        for k in keys
    ]


def _mask_key_from_stored(prefix: str, _key_hash: str) -> str:
    """Produce masked display from stored prefix (we don't have full key)."""
    if len(prefix) >= 7:
        return f"{prefix[:3]}{'•' * (len(prefix) - 7)}{prefix[-4:]}"
    return "ra_••••••••••••"


@router.post("/users/me/api-keys", response_model=ApiKeyCreateResponse)
async def create_api_key(
    body: ApiKeyCreateRequest = ApiKeyCreateRequest(),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Create an API key. Full key is returned only in this response; store it securely."""
    full_key, key_lookup_prefix, key_hash = _generate_managed_api_key()
    api_key_row = ApiKey(
        id=uuid.uuid4(),
        user_id=user.id,
        name=body.name,
        key_lookup_prefix=key_lookup_prefix,
        key_hash=key_hash,
    )
    db.add(api_key_row)
    await db.commit()
    await db.refresh(api_key_row)
    return ApiKeyCreateResponse(
        id=str(api_key_row.id),
        name=api_key_row.name,
        api_key=full_key,
        masked_display=_mask_key(full_key),
        created_at=api_key_row.created_at.isoformat(),
    )


@router.delete("/users/me/api-keys/{key_id}")
async def revoke_api_key(
    key_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Revoke (delete) an API key. It will stop working immediately."""
    result = await db.execute(
        select(ApiKey).where(ApiKey.id == key_id, ApiKey.user_id == user.id)
    )
    api_key_row = result.scalar_one_or_none()
    if not api_key_row:
        raise HTTPException(status_code=404, detail="API key not found")
    await db.delete(api_key_row)
    await db.commit()
    return {"status": "revoked"}

