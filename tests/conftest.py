"""Pytest configuration and fixtures"""

import pytest
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.pool import StaticPool

from src.database.session import Base
from src.database.models import *


@pytest.fixture
async def db_session():
    """Create test database session"""
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async_session = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with async_session() as session:
        yield session

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


@pytest.fixture
def mock_llm_provider():
    """Mock LLM provider"""
    from unittest.mock import AsyncMock, MagicMock

    provider = MagicMock()
    provider.generate = AsyncMock(return_value="Test response")
    provider.generate_structured = AsyncMock(return_value=MagicMock(model_dump=lambda: {"test": "data"}))
    provider.count_tokens = AsyncMock(return_value=100)
    provider.calculate_cost = MagicMock(return_value=0.01)
    provider.generate_embeddings = AsyncMock(return_value=[[0.1] * 1536])

    return provider

