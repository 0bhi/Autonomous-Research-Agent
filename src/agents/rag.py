"""RAG agent - retrieval"""

from .base import BaseAgent, AgentResult
from src.orchestration.input_builder import AgentInput
from src.models.llm import LLMProvider
from src.rag.retrieval import RetrievalPipeline
from src.rag.vector_store import QdrantVectorStore
from src.rag.embedder import Embedder
from src.rag.chunking import get_chunker
from src.orchestration.state import Document
import time


class RAGAgent(BaseAgent):
    """RAG agent - retrieves relevant context"""

    def __init__(self, llm_provider: LLMProvider, **kwargs):
        super().__init__("rag", llm_provider, **kwargs)
        vector_store = QdrantVectorStore()
        embedder = Embedder(llm_provider)
        self.retrieval_pipeline = RetrievalPipeline(vector_store, embedder)
        self.chunker = get_chunker("recursive")

    async def execute(self, agent_input: AgentInput) -> AgentResult:
        """Execute RAG agent"""
        start_time = time.time()

        query = agent_input.query or ""
        scraped_content = agent_input.scraped_content or {}

        # Check security (advisory)
        security_flags = self._check_security(query)

        # Index scraped content
        documents = [
            {"text": content, "source": url, "url": url}
            for url, content in scraped_content.items()
        ]

        if documents:
            # Chunk and index
            await self.retrieval_pipeline.index_documents(documents)

        # Retrieve relevant context
        retrieved_docs = await self.retrieval_pipeline.retrieve(query, limit=10)

        # Convert to Document objects
        documents_list = [
            Document(
                id=doc.id,
                text=doc.text,
                source=doc.source,
                url=doc.url,
                metadata=doc.metadata,
                score=doc.score,
            )
            for doc in retrieved_docs
        ]

        # Sanitize output
        output_dict = {
            "retrieved_context": [doc.model_dump() for doc in documents_list]
        }
        sanitized_output, sanitize_flags = self._sanitize_output(output_dict)
        security_flags.extend(sanitize_flags)

        duration = time.time() - start_time

        return AgentResult(
            output=sanitized_output,
            cost=0.0,  # Embedding costs handled separately
            duration=duration,
            security_flags=security_flags,
        )

