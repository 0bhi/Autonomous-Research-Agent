"""Temporal activities"""

import logging
from temporalio import activity
from temporalio.exceptions import ApplicationError
from typing import Dict, Any, Optional, List
from datetime import datetime
import uuid

logger = logging.getLogger(__name__)

from src.orchestration.state import ResearchState
from src.orchestration.input_builder import AgentInput
from src.agents.base import AgentResult
from src.agents.planner import PlannerAgent
from src.agents.search import SearchAgent
from src.agents.scraper import ScraperAgent
from src.agents.rag import RAGAgent
from src.agents.writer import WriterAgent
from src.agents.critic import CriticAgent
from src.models.providers.groq import GroqProvider
from src.models.providers.gemini_embedding import GeminiEmbeddingProvider
from src.models.providers.composite import CompositeProvider
from src.validation.agent_validators import get_validator
from src.validation.self_healing import SelfHealing
from src.rag.quality import RetrievalQualityScorer
from src.tools.web_search import WebSearchTool
from src.persistence.state_history import save_state_snapshot as persist_state_snapshot
from src.persistence.execution_trace import record_agent_step, AgentStep
from src.persistence.audit_log import log_audit_entry as persist_audit_entry
from src.database.session import AsyncSessionLocal
from sqlalchemy import select, update
from src.database.models import Job
from src.security.flag_manager import SecurityFlagManager


# Initialize agents lazily (in production, use dependency injection)
_llm_provider = None
_agents = None

def get_llm_provider():
    """Get or create LLM provider (Groq chat + Gemini embeddings)."""
    global _llm_provider
    if _llm_provider is None:
        _llm_provider = CompositeProvider(
            chat_provider=GroqProvider(),
            embedding_provider=GeminiEmbeddingProvider(),
        )
    return _llm_provider

def get_agents():
    """Get or create agents"""
    global _agents
    if _agents is None:
        llm_provider = get_llm_provider()
        _agents = {
            "planner": PlannerAgent(llm_provider),
            "search": SearchAgent(llm_provider),
            "scraper": ScraperAgent(llm_provider),
            "rag": RAGAgent(llm_provider),
            "writer": WriterAgent(llm_provider),
            "critic": CriticAgent(llm_provider),
        }
    return _agents


@activity.defn
async def execute_agent_activity(
    job_id: str, step_id: str, agent_name: str, agent_input: Dict[str, Any]
) -> Dict[str, Any]:
    """Execute agent activity"""
    logger.info("Executing agent: %s (job_id=%s)", agent_name, job_id)
    agents = get_agents()
    agent = agents.get(agent_name)
    if not agent:
        raise ValueError(f"Unknown agent: {agent_name}")

    # Convert dict to AgentInput
    input_obj = AgentInput(**agent_input)

    try:
        result = await agent.execute(input_obj)
    except Exception as e:
        logger.exception("Agent activity failed: %s (job_id=%s): %s", agent_name, job_id, e)
        raise

    # Normalize unexpected return types (defensive against provider streaming types)
    if not isinstance(result, AgentResult):
        logger.warning(
            "execute_agent_activity: agent %s returned %s instead of AgentResult (job_id=%s); wrapping",
            agent_name,
            type(result).__name__,
            job_id,
        )
        result = AgentResult(
            output={"raw": str(result)},
            cost=0.0,
            duration=0.0,
            security_flags=[],
            metadata={},
        )

    logger.info(
        "Completed agent: %s in %.1fs (job_id=%s)",
        agent_name,
        float(getattr(result, "duration", 0.0) or 0.0),
        job_id,
    )
    return {
        "output": result.output,
        "cost": result.cost,
        "duration": result.duration,
        "security_flags": [f.model_dump() for f in result.security_flags],
        "metadata": result.metadata,
    }


@activity.defn
async def validate_agent_output(
    agent_name: str, agent_result: Dict[str, Any]
) -> Dict[str, Any]:
    """Validate agent output (agent-aware)"""
    logger.info("validate_agent_output: start agent_name=%s", agent_name)
    validator = get_validator(agent_name)
    logger.info("validate_agent_output: got validator for %s, calling validate()", agent_name)
    output = agent_result.get("output", {})
    result = await validator.validate(output)
    logger.info(
        "validate_agent_output: validate() returned is_valid=%s confidence=%s for %s",
        result.is_valid,
        result.confidence_score,
        agent_name,
    )
    out = {
        "is_valid": result.is_valid,
        "confidence_score": result.confidence_score,
        "schema_errors": result.schema_errors,
        "semantic_errors": result.semantic_errors,
        "completeness_issues": result.completeness_issues,
        "hallucination_flags": result.hallucination_flags,
        "recommendations": result.recommendations,
    }
    logger.info("validate_agent_output: returning (agent_name=%s)", agent_name)
    return out


@activity.defn
async def self_heal_agent_output(
    agent_name: str,
    agent_result: Dict[str, Any],
    validation_result: Dict[str, Any],
) -> Dict[str, Any]:
    """Self-heal agent output"""
    logger.info("self_heal_agent_output: start agent_name=%s", agent_name)
    llm_provider = get_llm_provider()
    self_healing = SelfHealing(llm_provider)

    # Re-prompt with feedback
    healed_output = await self_healing.re_prompt_with_feedback(
        agent_name=agent_name,
        original_output=agent_result.get("output", {}),
        validation_result=type("ValidationResult", (), validation_result)(),
    )

    # Return updated result
    result = agent_result.copy()
    result["output"] = healed_output
    logger.info("self_heal_agent_output: done agent_name=%s", agent_name)
    return result


@activity.defn
async def score_retrieval_quality(
    retrieved_context: List[Dict[str, Any]], query: str
) -> Dict[str, Any]:
    """Score retrieval quality"""
    logger.info("score_retrieval_quality: start doc_count=%s", len(retrieved_context))
    from src.rag.quality import RetrievalQualityScorer, Document

    scorer = RetrievalQualityScorer()

    # Convert to Document objects
    docs = [
        Document(
            id=d.get("id", ""),
            text=d.get("text", ""),
            source=d.get("source", ""),
            url=d.get("url"),
            metadata=d.get("metadata", {}),
            score=d.get("score"),
        )
        for d in retrieved_context
    ]

    quality = scorer.assess_quality(docs, query)
    logger.info("score_retrieval_quality: done confidence=%s", quality.confidence)
    return {
        "confidence": quality.confidence,
        "diversity": quality.diversity,
        "coverage": quality.coverage,
        "source_count": quality.source_count,
        "is_sufficient": quality.is_sufficient,
        "recommendations": quality.recommendations,
    }


@activity.defn
async def re_search_activity(
    query: str, subtasks: List[str], seen_urls: List[str] = None,
) -> List[Dict[str, Any]]:
    """Re-search activity for low retrieval quality.

    Fetches new search results while filtering out URLs that have already been
    scraped/indexed (``seen_urls``) so the subsequent scraper + RAG pass
    operates on genuinely new content.
    """
    seen_set = set(seen_urls or [])
    logger.info(
        "re_search_activity: start query=%s subtasks_count=%s seen_urls=%s",
        query[:50], len(subtasks), len(seen_set),
    )
    search_tool = WebSearchTool()

    all_results: List[Dict[str, Any]] = []

    # Fetch more candidates than needed so we have room after filtering
    results, _ = await search_tool.search(query, num_results=10)
    all_results.extend(results)
    logger.info("re_search_activity: main query returned %s results", len(results))

    for subtask in subtasks[:3]:
        results, _ = await search_tool.search(subtask, num_results=5)
        all_results.extend(results)

    # Deduplicate and drop already-seen URLs
    filtered: List[Dict[str, Any]] = []
    seen_in_batch: set = set()
    for r in all_results:
        url = r.get("url", "")
        if url and url not in seen_set and url not in seen_in_batch:
            filtered.append(r)
            seen_in_batch.add(url)

    logger.info(
        "re_search_activity: done total_raw=%s after_filter=%s",
        len(all_results), len(filtered),
    )
    return filtered


@activity.defn
async def save_state_snapshot(
    job_id: str, state: Dict[str, Any], version: int
) -> Dict[str, Any]:
    """Save state snapshot to database"""
    logger.info("save_state_snapshot: start job_id=%s version=%s", job_id, version)
    try:
        uuid.UUID(job_id)
    except (ValueError, TypeError):
        raise ApplicationError(
            f"job_id must be a valid UUID (got {job_id!r}). "
            "Workflows started before Job-based IDs are not supported; start a new research job.",
            non_retryable=True,
        ) from None

    async with AsyncSessionLocal() as db:
        logger.info("save_state_snapshot: got db session, converting state (job_id=%s)", job_id)
        # Convert dict to ResearchState
        state_obj = ResearchState(**state)

        snapshot = await persist_state_snapshot(db, job_id, state_obj, version)
        logger.info("save_state_snapshot: persist_state_snapshot done (job_id=%s)", job_id)
        return {
            "id": str(snapshot.id),
            "version": snapshot.version,
            "timestamp": snapshot.timestamp.isoformat(),
        }


@activity.defn
async def record_execution_trace(
    job_id: str, step: Dict[str, Any]
) -> Dict[str, Any]:
    """Record execution trace to database"""
    step_id = step.get("step_id", "")
    agent_name = step.get("agent_name", "")
    logger.info("record_execution_trace: start job_id=%s step_id=%s agent=%s", job_id, step_id, agent_name)
    async with AsyncSessionLocal() as db:
        step_obj = AgentStep(
            step_id=step["step_id"],
            agent_name=step["agent_name"],
            input_data=step["input"],
            output_data=step["output"],
            timestamp=datetime.fromisoformat(step["timestamp"]),
            duration=step["duration"],
            status=step["status"],
        )
        logger.info("record_execution_trace: calling record_agent_step (job_id=%s)", job_id)
        trace = await record_agent_step(db, job_id, step_obj)
        logger.info("record_execution_trace: done (job_id=%s)", job_id)
        return {
            "id": str(trace.id),
            "step_id": trace.step_id,
            "timestamp": trace.timestamp.isoformat(),
        }


@activity.defn
async def log_audit_entry(
    job_id: str,
    step_id: Optional[str],
    action: str,
    details: Dict[str, Any],
    security_flags: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Log audit entry to database"""
    logger.info("log_audit_entry: start job_id=%s step_id=%s action=%s", job_id, step_id, action)
    async with AsyncSessionLocal() as db:
        entry = await persist_audit_entry(
            db, job_id, step_id, action, details, security_flags
        )
        logger.info("log_audit_entry: done job_id=%s", job_id)
        return {
            "id": str(entry.id),
            "timestamp": entry.timestamp.isoformat(),
        }


@activity.defn
async def update_job_status(job_id: str, status: str) -> Dict[str, Any]:
    """Update job status in DB (e.g. completed, failed)."""
    logger.info("update_job_status: start job_id=%s status=%s", job_id, status)
    try:
        job_uuid = uuid.UUID(job_id)
    except (ValueError, TypeError):
        logger.warning("update_job_status: invalid job_id=%s", job_id)
        return {"updated": False, "reason": "invalid_job_id"}
    async with AsyncSessionLocal() as db:
        await db.execute(
            update(Job).where(Job.id == job_uuid).values(status=status)
        )
        await db.commit()
    logger.info("update_job_status: done job_id=%s status=%s", job_id, status)
    return {"updated": True, "status": status}


@activity.defn
async def record_job_cost(job_id: str, total_tokens: int, total_cost: float) -> Dict[str, Any]:
    """Record aggregated cost/tokens for a completed job (single CostTracking row)."""
    logger.info(
        "record_job_cost: start job_id=%s tokens=%s cost=%s",
        job_id,
        total_tokens,
        total_cost,
    )
    try:
        from src.services.cost_tracker import CostTracker
    except Exception as e:
        logger.warning("record_job_cost: CostTracker import failed: %s", e)
        return {"recorded": False, "reason": "import_failed"}

    try:
        job_uuid = uuid.UUID(job_id)
    except (ValueError, TypeError):
        logger.warning("record_job_cost: invalid job_id=%s", job_id)
        return {"recorded": False, "reason": "invalid_job_id"}

    if total_tokens <= 0 and total_cost <= 0.0:
        logger.info("record_job_cost: nothing to record for job_id=%s", job_id)
        return {"recorded": False, "reason": "no_usage"}

    async with AsyncSessionLocal() as db:
        result = await db.execute(select(Job).where(Job.id == job_uuid))
        job = result.scalar_one_or_none()
        if not job:
            logger.warning("record_job_cost: job not found job_id=%s", job_id)
            return {"recorded": False, "reason": "job_not_found"}

        # For now, attribute all LLM usage to the primary chat provider.
        provider = "groq"
        entry = await CostTracker().record_cost(
            db=db,
            user_id=str(job.user_id),
            job_id=job_id,
            provider=provider,
            tokens=int(total_tokens),
            cost=float(total_cost),
        )
        logger.info(
            "record_job_cost: recorded cost entry %s for job_id=%s",
            entry.id,
            job_id,
        )
        return {
            "recorded": True,
            "entry_id": str(entry.id),
            "tokens": int(total_tokens),
            "cost": float(total_cost),
        }


@activity.defn
async def generate_pdf(job_id: str, report: str, citations: List[Dict[str, Any]] = None) -> str:
    """Generate PDF from report with citations"""
    logger.info("generate_pdf: start job_id=%s report_len=%s", job_id, len(report) if report else 0)
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.lib import colors
    import os

    # Create PDF
    pdf_dir = os.getenv("PDF_OUTPUT_DIR", "/tmp")
    os.makedirs(pdf_dir, exist_ok=True)
    pdf_path = os.path.join(pdf_dir, f"report_{job_id}.pdf")

    doc = SimpleDocTemplate(pdf_path, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    # Title style
    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#1a1a1a"),
        spaceAfter=30,
    )

    # Add title
    story.append(Paragraph("Research Report", title_style))
    story.append(Spacer(1, 0.3 * inch))

    # Add report content
    for paragraph in report.split("\n\n"):
        if paragraph.strip():
            # Check if it's a heading
            if paragraph.startswith("#"):
                level = len(paragraph) - len(paragraph.lstrip("#"))
                heading_text = paragraph.lstrip("#").strip()
                if level == 1:
                    story.append(Paragraph(heading_text, styles["Heading1"]))
                elif level == 2:
                    story.append(Paragraph(heading_text, styles["Heading2"]))
                else:
                    story.append(Paragraph(heading_text, styles["Heading3"]))
            else:
                story.append(Paragraph(paragraph, styles["Normal"]))
            story.append(Spacer(1, 12))

    # Add citations section
    if citations:
        story.append(PageBreak())
        story.append(Paragraph("References", styles["Heading1"]))
        story.append(Spacer(1, 0.2 * inch))

        citation_data = [["#", "Citation", "Source"]]
        for i, citation in enumerate(citations, 1):
            citation_data.append([
                str(i),
                citation.get("text", ""),
                citation.get("url", ""),
            ])

        citation_table = Table(citation_data, colWidths=[0.5 * inch, 4 * inch, 2 * inch])
        citation_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.grey),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 10),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 12),
                ("BACKGROUND", (0, 1), (-1, -1), colors.beige),
                ("GRID", (0, 0), (-1, -1), 1, colors.black),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ])
        )
        story.append(citation_table)

    doc.build(story)
    logger.info("generate_pdf: done job_id=%s path=%s", job_id, pdf_path)
    return pdf_path

