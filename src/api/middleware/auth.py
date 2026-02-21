"""Authentication middleware"""

import hashlib
import os
from uuid import UUID

import jwt
from fastapi import HTTPException, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from src.database.session import get_db
from src.database.models import User, ApiKey

# Lookup prefix length for api_keys table (must match key generation)
API_KEY_LOOKUP_PREFIX_LEN = 15


def _get_nextauth_secret() -> str:
    """Read at request time so env is set after load_dotenv in main. Stripped to avoid .env newline mismatch."""
    return (os.environ.get("NEXTAUTH_SECRET") or "").strip()


def _hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


async def _get_user_from_jwt(token: str, secret: str, db: AsyncSession) -> tuple[User | None, str | None]:
    """Validate NextAuth JWT; return (user or None, error_detail for 401)."""
    if not secret:
        return None, None
    try:
        payload = jwt.decode(
            token,
            secret,
            algorithms=["HS256"],
            options={"verify_exp": True},
        )
        user_id = payload.get("sub")
        if not user_id:
            return None, "Invalid session"
        try:
            uid = UUID(user_id)
        except ValueError:
            return None, "Invalid session"
        result = await db.execute(select(User).where(User.id == uid))
        user = result.scalar_one_or_none()
        if not user:
            return None, "User not found"
        return user, None
    except jwt.ExpiredSignatureError:
        return None, "Session expired. Please sign in again."
    except jwt.InvalidTokenError:
        return None, "Invalid session. Ensure NEXTAUTH_SECRET in webapp/.env.local matches and restart the API server."
    except ValueError:
        return None, "Invalid session"


async def _get_user_from_api_key(api_key: str, db: AsyncSession) -> User | None:
    """Resolve user from X-API-Key (managed key or legacy User.api_key)."""
    if not api_key:
        return None
    if len(api_key) >= API_KEY_LOOKUP_PREFIX_LEN and api_key.startswith("ra_"):
        prefix = api_key[:API_KEY_LOOKUP_PREFIX_LEN]
        result = await db.execute(
            select(ApiKey).where(ApiKey.key_lookup_prefix == prefix)
        )
        row = result.scalar_one_or_none()
        if row and row.key_hash == _hash_key(api_key):
            result = await db.execute(select(User).where(User.id == row.user_id))
            return result.scalar_one_or_none()
    result = await db.execute(select(User).where(User.api_key == api_key))
    return result.scalar_one_or_none()


async def get_current_user(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> User:
    """Get current user from Authorization Bearer (NextAuth JWT) or X-API-Key."""
    # 1) Try Bearer token (NextAuth session)
    auth_header = request.headers.get("Authorization")
    if auth_header and auth_header.startswith("Bearer "):
        token = auth_header[7:].strip()
        secret = _get_nextauth_secret()
        if not secret:
            raise HTTPException(
                status_code=503,
                detail="Session auth is misconfigured: NEXTAUTH_SECRET is not set on the API server. Set it in webapp/.env.local and restart the API server.",
            )
        user, err_detail = await _get_user_from_jwt(token, secret, db)
        if user:
            return user
        raise HTTPException(
            status_code=401,
            detail=err_detail or "Invalid or expired token",
        )

    # 2) Try X-API-Key (managed API keys or legacy web key)
    api_key = request.headers.get("X-API-Key", "").strip()
    user = await _get_user_from_api_key(api_key, db)
    if user:
        return user

    raise HTTPException(
        status_code=401,
        detail="API key or Bearer token required",
        headers={"WWW-Authenticate": "Bearer, ApiKey"},
    )

