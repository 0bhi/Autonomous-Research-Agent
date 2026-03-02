"""RAG retrieval pipeline"""

import logging
import re
from collections import Counter
from typing import List, Dict, Any, Optional
from .vector_store import QdrantVectorStore
from .embedder import Embedder
from .chunking import get_chunker
from src.orchestration.state import Document

logger = logging.getLogger(__name__)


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
    ) -> List[str]:
        """
        Index documents in vector store

        Args:
            documents: List of documents with 'text', 'source', 'url' keys
            chunking_strategy: Chunking strategy to use

        Returns:
            List of document IDs
        """
        all_chunks = []

        # Chunk documents
        for doc in documents:
            chunks = self.chunker.chunk(
                doc.get("text", ""),
                source=doc.get("source", ""),
                url=doc.get("url", ""),
            )
            all_chunks.extend(chunks)

        # Generate embeddings
        texts = [chunk["text"] for chunk in all_chunks]
        total_chunks = len(texts)
        logger.info("RAG index_documents: %s documents -> %s chunks to embed", len(documents), total_chunks)
        embeddings = await self.embedder.generate_embeddings(texts)
        logger.info("RAG index_documents: embedded all %s chunks", total_chunks)

        # Add to vector store
        document_ids = await self.vector_store.add_documents(
            documents=all_chunks,
            embeddings=embeddings,
        )

        return document_ids

    async def retrieve(
        self,
        query: str,
        limit: int = 10,
        score_threshold: Optional[float] = None,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:
        """
        Retrieve relevant documents

        Args:
            query: Query text
            limit: Maximum number of results
            score_threshold: Minimum similarity score
            filter_metadata: Optional metadata filters

        Returns:
            List of retrieved documents
        """
        # Generate query embedding
        query_embedding = await self.embedder.generate_embedding(query)

        # Search vector store
        results = await self.vector_store.search(
            query_embedding=query_embedding,
            limit=limit,
            score_threshold=score_threshold,
            filter_metadata=filter_metadata,
        )

        # Convert to Document objects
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
    ) -> List[Document]:
        """
        Hybrid retrieval (vector + keyword)

        Combines vector similarity from Qdrant with simple keyword overlap
        scoring over the retrieved texts, then re-ranks by a weighted score.

        This avoids a second storage layer while still giving keyword-heavy
        queries extra influence in the final ranking.
        """
        # First, retrieve a wider candidate set using vector search only
        candidate_limit = max(limit * 3, limit)
        vector_results = await self.retrieve(query, limit=candidate_limit)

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

