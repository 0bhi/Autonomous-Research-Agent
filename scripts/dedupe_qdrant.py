#!/usr/bin/env python3
"""
Delete duplicate embeddings from the Qdrant collection.

Duplicates are identified by normalized text content (strip + collapse whitespace).
The first occurrence is kept; subsequent duplicates are deleted.

Uses QDRANT_HOST, QDRANT_PORT, QDRANT_COLLECTION from the environment
(loads .env from project root if present).

Usage:
  python scripts/dedupe_qdrant.py           # dry run (report only)
  python scripts/dedupe_qdrant.py --delete # actually delete duplicates
"""

import os
import re
import sys
from pathlib import Path

# Load .env from project root
_project_root = Path(__file__).resolve().parent.parent
_env = _project_root / ".env"
if _env.exists():
    from dotenv import load_dotenv
    load_dotenv(_env)

from qdrant_client import QdrantClient


def normalize_text(text: str) -> str:
    """Normalize text for duplicate detection (strip, collapse whitespace)."""
    if not text or not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text.strip())


def main() -> None:
    do_delete = "--delete" in sys.argv
    if not do_delete:
        print("Dry run (no deletions). Use --delete to remove duplicates.\n")

    host = os.getenv("QDRANT_HOST", "localhost")
    port = int(os.getenv("QDRANT_PORT", "6333"))
    collection_name = os.getenv("QDRANT_COLLECTION", "research_documents")

    client = QdrantClient(host=host, port=port)

    try:
        info = client.get_collection(collection_name)
    except Exception as e:
        print(f"Error: Collection {collection_name!r} not found or unreachable: {e}")
        sys.exit(1)

    total_points = info.points_count
    print(f"Collection: {collection_name}")
    print(f"Total points: {total_points}\n")

    if total_points == 0:
        print("Nothing to dedupe.")
        return

    seen_normalized: dict[str, str] = {}  # normalized_text -> first point_id (kept)
    to_delete: list = []  # point ids to delete
    batch_size = 100
    offset = None
    scanned = 0

    while True:
        records, next_offset = client.scroll(
            collection_name=collection_name,
            limit=batch_size,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for rec in records:
            scanned += 1
            payload = rec.payload or {}
            text = payload.get("text", "")
            key = normalize_text(text)
            point_id = rec.id
            if key in seen_normalized:
                to_delete.append(point_id)
            else:
                seen_normalized[key] = point_id
        if next_offset is None:
            break
        offset = next_offset

    duplicate_count = len(to_delete)
    unique_count = len(seen_normalized)

    print(f"Scanned: {scanned}")
    print(f"Unique (by normalized text): {unique_count}")
    print(f"Duplicates to remove: {duplicate_count}")

    if duplicate_count == 0:
        print("No duplicates found.")
        return

    if not do_delete:
        print("\nRe-run with --delete to delete these points.")
        return

    # Delete in batches
    delete_batch_size = 100
    deleted = 0
    for i in range(0, len(to_delete), delete_batch_size):
        batch = to_delete[i : i + delete_batch_size]
        client.delete(
            collection_name=collection_name,
            points_selector=batch,
        )
        deleted += len(batch)
        print(f"Deleted {deleted}/{duplicate_count} points...")

    print(f"Done. Deleted {deleted} duplicate points.")


if __name__ == "__main__":
    main()
