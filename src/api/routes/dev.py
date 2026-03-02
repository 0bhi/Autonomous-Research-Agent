"""Dev-only API: browse Qdrant embeddings and run RAG + writer + critic without full workflow.

Uses the same LLM stack as the workflow (Groq for chat, Gemini for embeddings) so you can
debug and correct writer/critic code without re-running scrape and embedding.
"""

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
from typing import Optional, Any, List, Dict

from src.rag.vector_store import QdrantVectorStore
from src.workflows.activities import get_llm_provider, get_agents
from src.orchestration.input_builder import AgentInputBuilder
from src.orchestration.state import ResearchState, Document, Citation

router = APIRouter()


# --- See embeddings ---


@router.get("/embeddings")
async def list_embeddings(
    limit: int = Query(100, ge=1, le=500),
    offset: Optional[str] = Query(None, description="Next page offset from previous response"),
    text_preview_len: int = Query(200, ge=0, le=2000),
) -> dict:
    """
    List embeddings already stored in Qdrant (collection info + paginated points).
    Use this to see what has been scraped and embedded without re-running the workflow.
    """
    try:
        store = QdrantVectorStore()
        info = await store.get_collection_info()
        points, next_offset = await store.list_points(
            limit=limit,
            offset=offset,
            text_preview_len=text_preview_len,
        )
        return {
            "collection": info,
            "points": points,
            "next_offset": str(next_offset) if next_offset is not None else None,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Qdrant error: {e}") from e


# --- Run from RAG (Option A: fast iteration) ---


class RunFromRagRequest(BaseModel):
    """Request to run RAG retrieve + writer + critic on existing embeddings."""
    query: str
    user_id: str = "dev"
    retrieval_limit: int = 10
    job_id: Optional[str] = None


class RunFromRagResponse(BaseModel):
    """Response with report, citations, and evaluation (no job, no PDF)."""
    report: str
    citations: List[Dict[str, Any]]
    evaluation: Optional[Dict[str, Any]] = None
    retrieval_count: int
    error: Optional[str] = None


@router.post("/run-from-rag", response_model=RunFromRagResponse)
async def run_from_rag(request: RunFromRagRequest) -> RunFromRagResponse:
    """
    Run only retrieval (from existing Qdrant) then writer then critic.
    Uses the same Groq chat provider as the workflow so you can debug writer/critic code
    without re-running scrape or embedding.
    """
    # Use same provider and agents as workflow (Groq for chat)
    llm_provider = get_llm_provider()
    agents = get_agents()

    # Retrieve from existing Qdrant (no indexing), optionally scoped to a job
    rag_agent = agents["rag"]
    retrieved_docs = await rag_agent.retrieval_pipeline.retrieve(
        request.query,
        limit=request.retrieval_limit,
        job_id=request.job_id,
    )

    if not retrieved_docs:
        return RunFromRagResponse(
            report="",
            citations=[],
            evaluation=None,
            retrieval_count=0,
            error="No documents found in Qdrant for this query. Run a full workflow first to scrape and embed.",
        )

    # Build minimal state so writer and critic get what they need
    state = ResearchState(
        query=request.query,
        user_id=request.user_id,
        subtasks=[request.query],
        search_results=[],
        scraped_content={},
        retrieved_context=[
            Document(
                id=doc.id,
                text=doc.text,
                source=doc.source,
                url=doc.url,
                metadata=doc.metadata or {},
                score=doc.score,
            )
            for doc in retrieved_docs
        ],
        report=None,
        citations=[],
        evaluation=None,
        cost=0.0,
        errors=[],
        security_flags_summary={},
        current_agent=None,
        is_complete=False,
        step_count=0,
    )

    input_builder = AgentInputBuilder()

    # Writer (uses Groq via llm_provider)
    writer_input = input_builder.build_agent_input(state, "writer")
    writer_result = await agents["writer"].execute(writer_input)
    report_data = writer_result.output or {}
    state.report = report_data.get("report", "")
    state.citations = [
        Citation(
            text=c.get("text", ""),
            url=c.get("url", ""),
            source=c.get("source", ""),
        )
        for c in report_data.get("citations", [])
    ]

    # Critic (uses Groq)
    critic_input = input_builder.build_agent_input(state, "critic")
    critic_result = await agents["critic"].execute(critic_input)
    eval_data = (critic_result.output or {}).get("evaluation")
    state.evaluation = eval_data

    return RunFromRagResponse(
        report=state.report or "",
        citations=[c.model_dump() for c in state.citations],
        evaluation=eval_data,
        retrieval_count=len(retrieved_docs),
        error=None,
    )
