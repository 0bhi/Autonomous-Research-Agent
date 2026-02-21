"""Temporal activities"""

from temporalio import activity
from temporalio.exceptions import ApplicationError
from typing import Dict, Any, Optional, List
from datetime import datetime
import uuid

from src.orchestration.state import ResearchState
from src.orchestration.input_builder import AgentInput
from src.agents.base import AgentResult
from src.agents.planner import PlannerAgent
from src.agents.search import SearchAgent
from src.agents.scraper import ScraperAgent
from src.agents.rag import RAGAgent
from src.agents.writer import WriterAgent
from src.agents.critic import CriticAgent
from src.models.providers.openai import OpenAIProvider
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
    """Get or create LLM provider"""
    global _llm_provider
    if _llm_provider is None:
        _llm_provider = OpenAIProvider()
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
    agents = get_agents()
    agent = agents.get(agent_name)
    if not agent:
        raise ValueError(f"Unknown agent: {agent_name}")

    # Convert dict to AgentInput
    input_obj = AgentInput(**agent_input)

    # Execute agent
    result = await agent.execute(input_obj)

    # Convert to dict for serialization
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
    validator = get_validator(agent_name)
    result = await validator.validate(agent_result.get("output", {}))

    return {
        "is_valid": result.is_valid,
        "confidence_score": result.confidence_score,
        "schema_errors": result.schema_errors,
        "semantic_errors": result.semantic_errors,
        "completeness_issues": result.completeness_issues,
        "hallucination_flags": result.hallucination_flags,
        "recommendations": result.recommendations,
    }


@activity.defn
async def self_heal_agent_output(
    agent_name: str,
    agent_result: Dict[str, Any],
    validation_result: Dict[str, Any],
) -> Dict[str, Any]:
    """Self-heal agent output"""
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
    return result


@activity.defn
async def score_retrieval_quality(
    retrieved_context: List[Dict[str, Any]], query: str
) -> Dict[str, Any]:
    """Score retrieval quality"""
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

    return {
        "confidence": quality.confidence,
        "diversity": quality.diversity,
        "coverage": quality.coverage,
        "source_count": quality.source_count,
        "is_sufficient": quality.is_sufficient,
        "recommendations": quality.recommendations,
    }


@activity.defn
async def re_search_activity(query: str, subtasks: List[str]) -> List[Dict[str, Any]]:
    """Re-search activity for low retrieval quality"""
    search_tool = WebSearchTool()

    # Expand search with alternative queries
    all_results = []

    # Search main query with variations
    results, _ = await search_tool.search(query, num_results=5)
    all_results.extend(results)

    # Search subtasks
    for subtask in subtasks[:3]:
        results, _ = await search_tool.search(subtask, num_results=3)
        all_results.extend(results)

    return all_results


@activity.defn
async def save_state_snapshot(
    job_id: str, state: Dict[str, Any], version: int
) -> Dict[str, Any]:
    """Save state snapshot to database"""
    try:
        uuid.UUID(job_id)
    except (ValueError, TypeError):
        raise ApplicationError(
            f"job_id must be a valid UUID (got {job_id!r}). "
            "Workflows started before Job-based IDs are not supported; start a new research job.",
            non_retryable=True,
        ) from None

    async with AsyncSessionLocal() as db:
        # Convert dict to ResearchState
        state_obj = ResearchState(**state)

        snapshot = await persist_state_snapshot(db, job_id, state_obj, version)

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

        trace = await record_agent_step(db, job_id, step_obj)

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
    async with AsyncSessionLocal() as db:
        entry = await persist_audit_entry(
            db, job_id, step_id, action, details, security_flags
        )

        return {
            "id": str(entry.id),
            "timestamp": entry.timestamp.isoformat(),
        }


@activity.defn
async def update_job_status(job_id: str, status: str) -> Dict[str, Any]:
    """Update job status in DB (e.g. completed, failed)."""
    try:
        job_uuid = uuid.UUID(job_id)
    except (ValueError, TypeError):
        return {"updated": False, "reason": "invalid_job_id"}
    async with AsyncSessionLocal() as db:
        await db.execute(
            update(Job).where(Job.id == job_uuid).values(status=status)
        )
        await db.commit()
    return {"updated": True, "status": status}


@activity.defn
async def generate_pdf(job_id: str, report: str, citations: List[Dict[str, Any]] = None) -> str:
    """Generate PDF from report with citations"""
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

    return pdf_path

