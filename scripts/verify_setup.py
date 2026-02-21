#!/usr/bin/env python3
"""Verify codebase setup"""

import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv

def check_env_file():
    """Check if .env file exists"""
    env_path = project_root / ".env"
    if not env_path.exists():
        print("❌ .env file not found")
        return False
    print("✓ .env file exists")
    return True

def check_env_vars():
    """Check critical environment variables"""
    load_dotenv()
    required = {
        "POSTGRES_HOST": os.getenv("POSTGRES_HOST"),
        "POSTGRES_DB": os.getenv("POSTGRES_DB"),
        "QDRANT_HOST": os.getenv("QDRANT_HOST"),
        "REDIS_HOST": os.getenv("REDIS_HOST"),
        "TEMPORAL_HOST": os.getenv("TEMPORAL_HOST"),
    }

    optional = {
        "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY"),
        "SERPAPI_KEY": os.getenv("SERPAPI_KEY"),
        "TAVILY_API_KEY": os.getenv("TAVILY_API_KEY"),
    }

    all_ok = True
    print("\nRequired environment variables:")
    for key, value in required.items():
        if value:
            print(f"  ✓ {key}: {value}")
        else:
            print(f"  ❌ {key}: NOT SET")
            all_ok = False

    print("\nOptional environment variables:")
    for key, value in optional.items():
        if value and value != "your_openai_api_key_here":
            print(f"  ✓ {key}: SET")
        else:
            print(f"  ⚠ {key}: NOT SET (optional)")

    return all_ok

def check_database():
    """Check database connection"""
    try:
        from src.database.session import engine
        from sqlalchemy import text
        import asyncio

        async def test_connection():
            async with engine.connect() as conn:
                result = await conn.execute(text("SELECT 1"))
                return True

        asyncio.run(test_connection())
        print("\n✓ Database connection successful")
        return True
    except Exception as e:
        print(f"\n❌ Database connection failed: {e}")
        return False

def check_qdrant():
    """Check Qdrant connection and collection"""
    try:
        from src.rag.vector_store import QdrantVectorStore
        vs = QdrantVectorStore()
        print("✓ Qdrant connection successful")
        print("✓ Qdrant collection initialized")
        return True
    except Exception as e:
        print(f"\n❌ Qdrant connection failed: {e}")
        return False

def check_redis():
    """Check Redis connection"""
    try:
        import redis
        r = redis.Redis(
            host=os.getenv("REDIS_HOST", "localhost"),
            port=int(os.getenv("REDIS_PORT", "6379")),
            decode_responses=True
        )
        r.ping()
        print("✓ Redis connection successful")
        return True
    except Exception as e:
        print(f"\n❌ Redis connection failed: {e}")
        return False

def check_temporal():
    """Check Temporal connection"""
    try:
        from temporalio.client import Client
        import asyncio

        async def test_temporal():
            host = os.getenv("TEMPORAL_HOST", "localhost:7233")
            client = await Client.connect(target_host=host)
            return True

        asyncio.run(test_temporal())
        print("✓ Temporal connection successful")
        return True
    except Exception as e:
        print(f"\n❌ Temporal connection failed: {e}")
        return False

def check_dependencies():
    """Check if critical dependencies are installed"""
    try:
        import fastapi
        import uvicorn
        import temporalio
        import qdrant_client
        import redis
        import sqlalchemy
        import alembic
        print("✓ All critical dependencies installed")
        return True
    except ImportError as e:
        print(f"\n❌ Missing dependency: {e}")
        return False

def main():
    """Run all checks"""
    print("=" * 60)
    print("Autonomous Research Agent - Setup Verification")
    print("=" * 60)

    results = []

    print("\n[1/7] Checking .env file...")
    results.append(check_env_file())

    print("\n[2/7] Checking environment variables...")
    results.append(check_env_vars())

    print("\n[3/7] Checking dependencies...")
    results.append(check_dependencies())

    print("\n[4/7] Checking database connection...")
    results.append(check_database())

    print("\n[5/7] Checking Qdrant connection...")
    results.append(check_qdrant())

    print("\n[6/7] Checking Redis connection...")
    results.append(check_redis())

    print("\n[7/7] Checking Temporal connection...")
    results.append(check_temporal())

    print("\n" + "=" * 60)
    print("Setup Verification Summary")
    print("=" * 60)

    if all(results):
        print("\n✅ All checks passed! The codebase is ready to use.")
        print("\nNext steps:")
        print("  1. Set OPENAI_API_KEY in .env file (required for LLM features)")
        print("  2. Optionally set SERPAPI_KEY or TAVILY_API_KEY for web search")
        print("  3. Start the API: make run")
        print("  4. Start the worker: make run-worker")
        return 0
    else:
        print("\n⚠️  Some checks failed. Please review the errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())

