"""Qdrant vector store integration"""

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)
from typing import List, Dict, Optional, Any, Tuple
import os
from uuid import uuid4


class QdrantVectorStore:
    """Qdrant vector store for document embeddings"""

    def __init__(self):
        self.host = os.getenv("QDRANT_HOST", "localhost")
        self.port = int(os.getenv("QDRANT_PORT", "6333"))
        self.collection_name = os.getenv("QDRANT_COLLECTION", "research_documents")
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
                        size=1536,  # OpenAI ada-002 embedding size
                        distance=Distance.COSINE,
                    ),
                )
        except Exception as e:
            # Collection might already exist, which is fine
            pass

    async def add_documents(
        self,
        documents: List[Dict[str, Any]],
        embeddings: List[List[float]],
        metadatas: Optional[List[Dict[str, Any]]] = None,
    ) -> List[str]:
        """
        Add documents to the vector store

        Args:
            documents: List of document dictionaries with 'text' and 'id' keys
            embeddings: List of embedding vectors
            metadatas: Optional list of metadata dictionaries

        Returns:
            List of document IDs
        """
        points = []
        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            point_id = doc.get("id", str(uuid4()))
            metadata = {
                "text": doc.get("text", ""),
                "source": doc.get("source", ""),
                "url": doc.get("url", ""),
                "chunk_index": doc.get("chunk_index", i),
            }
            if metadatas and i < len(metadatas):
                metadata.update(metadatas[i])

            points.append(
                PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload=metadata,
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
        )

        return [point.id for point in points]

    async def search(
        self,
        query_embedding: List[float],
        limit: int = 10,
        score_threshold: Optional[float] = None,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Search for similar documents

        Args:
            query_embedding: Query embedding vector
            limit: Maximum number of results
            score_threshold: Minimum similarity score
            filter_metadata: Optional metadata filters

        Returns:
            List of search results with text, metadata, and score
        """
        # Build filter if provided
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
                "text_preview": (text[:text_preview_len] + "…") if len(text) > text_preview_len else text,
                "source": payload.get("source", ""),
                "url": payload.get("url", ""),
                "metadata": {k: v for k, v in payload.items() if k not in ("text", "source", "url")},
            })
        return points, next_page_offset

