"""Qdrant vector store integration with content-hash deduplication and job isolation."""

import logging
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    PayloadSchemaType,
)
from typing import List, Dict, Optional, Any, Tuple
import os
from uuid import uuid4

logger = logging.getLogger(__name__)


class QdrantVectorStore:
    """Qdrant vector store for document embeddings.

    Uses content_hash (SHA-256 of normalized text) as point IDs for global
    deduplication.  Each point carries a ``jobs`` payload field (list of
    job-id strings) so that retrieval can be scoped to a single job via
    Qdrant's MatchAny / MatchValue filter on the keyword-indexed ``jobs``
    field.
    """

    def __init__(self):
        self.host = os.getenv("QDRANT_HOST", "localhost")
        self.port = int(os.getenv("QDRANT_PORT", "6333"))
        self.collection_name = os.getenv("QDRANT_COLLECTION", "research_documents_v2")
        self.client = QdrantClient(host=self.host, port=self.port)
        self._ensure_collection()

    def _ensure_collection(self):
        """Ensure collection exists with proper configuration"""
        try:
            collections = self.client.get_collections()
            collection_names = [c.name for c in collections.collections]

            if self.collection_name not in collection_names:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=1536,
                        distance=Distance.COSINE,
                    ),
                )
            self._ensure_payload_index()
        except Exception:
            pass

    def _ensure_payload_index(self):
        """Create a keyword payload index on ``jobs`` for fast filtering."""
        try:
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="jobs",
                field_schema=PayloadSchemaType.KEYWORD,
            )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Write helpers
    # ------------------------------------------------------------------

    async def add_documents(
        self,
        documents: List[Dict[str, Any]],
        embeddings: List[List[float]],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        job_id: Optional[str] = None,
    ) -> List[str]:
        """
        Upsert *new* documents into Qdrant using ``content_hash`` as point id.

        Each document dict is expected to contain a ``content_hash`` key
        (pre-computed by the retrieval pipeline).  The ``jobs`` payload
        field is initialised to ``[job_id]`` when provided.

        Args:
            documents: List of document dicts (must include ``content_hash``).
            embeddings: Parallel list of embedding vectors.
            metadatas: Optional extra metadata per document.
            job_id: Current job identifier.

        Returns:
            List of point IDs that were upserted.
        """
        points = []
        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            content_hash = doc.get("content_hash", str(uuid4()))
            payload = {
                "text": doc.get("text", ""),
                "source": doc.get("source", ""),
                "url": doc.get("url", ""),
                "chunk_index": doc.get("chunk_index", i),
                "content_hash": content_hash,
                "jobs": [job_id] if job_id else [],
            }
            if metadatas and i < len(metadatas):
                payload.update(metadatas[i])

            points.append(
                PointStruct(
                    id=content_hash,
                    vector=embedding,
                    payload=payload,
                )
            )

        if points:
            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
            )

        return [p.id for p in points]

    async def get_existing_points(
        self, content_hashes: List[str]
    ) -> Dict[str, Dict[str, Any]]:
        """Return ``{content_hash: payload}`` for hashes that already exist."""
        if not content_hashes:
            return {}
        try:
            results = self.client.retrieve(
                collection_name=self.collection_name,
                ids=content_hashes,
                with_payload=True,
                with_vectors=False,
            )
            return {str(pt.id): (pt.payload or {}) for pt in results}
        except Exception as exc:
            logger.warning("get_existing_points failed: %s", exc)
            return {}

    async def attach_job_to_points(
        self, content_hashes: List[str], job_id: str
    ) -> None:
        """Append *job_id* to the ``jobs`` list of every listed point
        (only if not already present)."""
        if not content_hashes or not job_id:
            return

        existing = await self.get_existing_points(content_hashes)
        for h, payload in existing.items():
            current_jobs: list = payload.get("jobs", [])
            if job_id not in current_jobs:
                updated_jobs = current_jobs + [job_id]
                try:
                    self.client.set_payload(
                        collection_name=self.collection_name,
                        payload={"jobs": updated_jobs},
                        points=[h],
                    )
                except Exception as exc:
                    logger.warning("attach_job_to_points failed for %s: %s", h, exc)

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    async def search(
        self,
        query_embedding: List[float],
        limit: int = 10,
        score_threshold: Optional[float] = None,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Search for similar documents.

        ``filter_metadata`` keys are matched with Qdrant ``MatchValue``
        which, for array payload fields like ``jobs``, matches when the
        array *contains* the given value.

        Args:
            query_embedding: Query embedding vector
            limit: Maximum number of results
            score_threshold: Minimum similarity score
            filter_metadata: Optional metadata filters (e.g. ``{"jobs": "<job_id>"}``)

        Returns:
            List of search results with text, metadata, and score
        """
        filter_condition = None
        if filter_metadata:
            conditions = []
            for key, value in filter_metadata.items():
                conditions.append(
                    FieldCondition(key=key, match=MatchValue(value=value))
                )
            if conditions:
                filter_condition = Filter(must=conditions)

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            limit=limit,
            score_threshold=score_threshold,
            query_filter=filter_condition,
        )
        results = response.points

        return [
            {
                "id": result.id,
                "text": (result.payload or {}).get("text", ""),
                "source": (result.payload or {}).get("source", ""),
                "url": (result.payload or {}).get("url", ""),
                "metadata": result.payload or {},
                "score": result.score,
            }
            for result in results
        ]

    # ------------------------------------------------------------------
    # Management helpers
    # ------------------------------------------------------------------

    async def delete_documents(self, document_ids: List[str]) -> bool:
        """Delete documents by IDs"""
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=document_ids,
            )
            return True
        except Exception:
            return False

    async def get_collection_info(self) -> Dict[str, Any]:
        """Get collection information"""
        collection_info = self.client.get_collection(self.collection_name)
        config = collection_info.config
        if config is not None and hasattr(config, "model_dump"):
            config_dict = config.model_dump()
        elif config is not None and hasattr(config, "dict"):
            config_dict = config.dict()
        else:
            config_dict = None
        return {
            "name": self.collection_name,
            "points_count": collection_info.points_count,
            "vectors_count": getattr(
                collection_info, "indexed_vectors_count", collection_info.points_count
            ),
            "config": config_dict,
        }

    async def list_points(
        self,
        limit: int = 100,
        offset: Optional[Any] = None,
        text_preview_len: int = 200,
    ) -> Tuple[List[Dict[str, Any]], Optional[Any]]:
        """
        List points (embeddings) in the collection with payload, for browsing.

        Args:
            limit: Max number of points to return.
            offset: Pagination offset (point ID from previous response, or None for first page).
            text_preview_len: Max length of text field in response for preview.

        Returns:
            (list of point dicts with id, text, source, url, text_preview, metadata), next_offset.
        """
        result, next_page_offset = self.client.scroll(
            collection_name=self.collection_name,
            limit=limit,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        points = []
        for pt in result:
            payload = pt.payload or {}
            text = payload.get("text", "")
            points.append({
                "id": str(pt.id),
                "text": text,
                "text_preview": (text[:text_preview_len] + "\u2026") if len(text) > text_preview_len else text,
                "source": payload.get("source", ""),
                "url": payload.get("url", ""),
                "metadata": {k: v for k, v in payload.items() if k not in ("text", "source", "url")},
            })
        return points, next_page_offset

