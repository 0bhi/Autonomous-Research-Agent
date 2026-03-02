"""RAG retrieval pipeline"""

import hashlib
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from .vector_store import QdrantVectorStore
from .embedder import Embedder
from .chunking import get_chunker
from src.orchestration.state import Document

logger = logging.getLogger(__name__)


def compute_content_hash(text: str) -> str:
    """Deterministic SHA-256 hash of normalized text, used as the Qdrant point id."""
    normalized = " ".join(text.split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


@dataclass
class IndexResult:
    """Returned by ``index_documents`` so callers can see dedup statistics."""
    content_hashes: List[str] = field(default_factory=list)
    total_chunks: int = 0
    new_chunks_embedded: int = 0
    reused_chunks: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_chunks": self.total_chunks,
            "new_chunks_embedded": self.new_chunks_embedded,
            "reused_chunks": self.reused_chunks,
        }


class RetrievalPipeline:
    """RAG retrieval pipeline"""

    def __init__(
        self,
        vector_store: QdrantVectorStore,
        embedder: Embedder,
        chunking_strategy: str = "recursive",
    ):
        self.vector_store = vector_store
        self.embedder = embedder
        self.chunker = get_chunker(chunking_strategy)

    async def index_documents(
        self,
        documents: List[Dict[str, str]],
        chunking_strategy: str = "recursive",
        job_id: Optional[str] = None,
    ) -> IndexResult:
        """
        Index documents in vector store with content-hash deduplication.

        For each chunk:
        - Compute a stable content_hash (SHA-256 of normalized text).
        - If the hash already exists in Qdrant, skip embedding and just
          attach the current job_id to the existing point's ``jobs`` list.
        - Otherwise embed the chunk and upsert a new point.

        Args:
            documents: List of documents with 'text', 'source', 'url' keys
            chunking_strategy: Chunking strategy to use
            job_id: Job identifier for Qdrant isolation

        Returns:
            IndexResult with content hashes and dedup statistics.
        """
        all_chunks = []

        for doc in documents:
            chunks = self.chunker.chunk(
                doc.get("text", ""),
                source=doc.get("source", ""),
                url=doc.get("url", ""),
            )
            all_chunks.extend(chunks)

        if not all_chunks:
            return IndexResult()

        for chunk in all_chunks:
            chunk["content_hash"] = compute_content_hash(chunk.get("text", ""))

        all_hashes = [chunk["content_hash"] for chunk in all_chunks]
        unique_hashes = list(dict.fromkeys(all_hashes))

        existing_points = await self.vector_store.get_existing_points(unique_hashes)
        existing_hashes = set(existing_points.keys())

        new_chunks: List[Dict[str, Any]] = []
        seen_new_hashes: set = set()
        for chunk in all_chunks:
            h = chunk["content_hash"]
            if h not in existing_hashes and h not in seen_new_hashes:
                new_chunks.append(chunk)
                seen_new_hashes.add(h)

        total_chunks = len(all_chunks)
        new_count = len(new_chunks)
        reused_count = len(unique_hashes) - new_count
        logger.info(
            "RAG index_documents: %s documents -> %s chunks (%s new, %s reused)",
            len(documents), total_chunks, new_count, reused_count,
        )

        if new_chunks:
            texts_to_embed = [c["text"] for c in new_chunks]
            embeddings = await self.embedder.generate_embeddings(texts_to_embed)
            logger.info("RAG index_documents: embedded %s new chunks", new_count)

            await self.vector_store.add_documents(
                documents=new_chunks,
                embeddings=embeddings,
                job_id=job_id,
            )

        if job_id and existing_hashes:
            await self.vector_store.attach_job_to_points(
                content_hashes=list(existing_hashes),
                job_id=job_id,
            )

        return IndexResult(
            content_hashes=unique_hashes,
            total_chunks=total_chunks,
            new_chunks_embedded=new_count,
            reused_chunks=reused_count,
        )

    async def retrieve(
        self,
        query: str,
        limit: int = 10,
        score_threshold: Optional[float] = None,
        filter_metadata: Optional[Dict[str, Any]] = None,
        job_id: Optional[str] = None,
    ) -> List[Document]:
        """
        Retrieve relevant documents, optionally scoped to a single job.

        Args:
            query: Query text
            limit: Maximum number of results
            score_threshold: Minimum similarity score
            filter_metadata: Optional metadata filters
            job_id: If provided, only return documents belonging to this job

        Returns:
            List of retrieved documents
        """
        effective_filter = dict(filter_metadata) if filter_metadata else {}
        if job_id:
            effective_filter["jobs"] = job_id

        query_embedding = await self.embedder.generate_embedding(query)

        results = await self.vector_store.search(
            query_embedding=query_embedding,
            limit=limit,
            score_threshold=score_threshold,
            filter_metadata=effective_filter if effective_filter else None,
        )

        documents = [
            Document(
                id=result["id"],
                text=result["text"],
                source=result["source"],
                url=result.get("url"),
                metadata=result.get("metadata", {}),
                score=result.get("score"),
            )
            for result in results
        ]

        return documents

    async def hybrid_retrieve(
        self,
        query: str,
        limit: int = 10,
        vector_weight: float = 0.7,
        job_id: Optional[str] = None,
    ) -> List[Document]:
        """
        Hybrid retrieval (vector + keyword)

        Combines vector similarity from Qdrant with simple keyword overlap
        scoring over the retrieved texts, then re-ranks by a weighted score.

        This avoids a second storage layer while still giving keyword-heavy
        queries extra influence in the final ranking.
        """
        candidate_limit = max(limit * 3, limit)
        vector_results = await self.retrieve(query, limit=candidate_limit, job_id=job_id)

        if not vector_results:
            return []

        # Tokenize query into keywords (drop very short tokens)
        query_terms = [
            term.lower()
            for term in re.findall(r"\w+", query)
            if len(term) > 2
        ]
        if not query_terms:
            # No meaningful keywords; fall back to pure vector ranking
            return vector_results[:limit]

        def keyword_score(text: str) -> float:
            """Compute a simple keyword-overlap score in [0, 1]."""
            if not text:
                return 0.0
            tokens = [t.lower() for t in re.findall(r"\w+", text)]
            if not tokens:
                return 0.0
            counts = Counter(tokens)
            matches = sum(counts.get(term, 0) for term in query_terms)
            # Normalize by total token count to keep score bounded
            return min(matches / float(len(tokens)), 1.0)

        scored: List[tuple[float, Document]] = []
        for doc in vector_results:
            vscore = float(getattr(doc, "score", 0.0) or 0.0)
            kscore = keyword_score(doc.text or "")
            hybrid_score = (vector_weight * vscore) + ((1.0 - vector_weight) * kscore)
            scored.append((hybrid_score, doc))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [doc for _, doc in scored[:limit]]

