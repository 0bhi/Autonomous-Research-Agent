"""Report endpoints"""

import os
import uuid as uuid_module

from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import FileResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from temporalio.client import Client

from src.database.session import get_db
from src.database.models import Report, Job
from src.api.middleware.auth import get_current_user
from src.database.models import User
from src.workflows.research_workflow import ResearchWorkflow
from src.persistence.state_history import get_state_history

router = APIRouter()

PDF_DIR = os.getenv("PDF_OUTPUT_DIR", "/tmp")


def _is_workflow_id(value: str) -> bool:
    return value.startswith("research-")


def _user_owns_workflow(workflow_id: str, user_id: str) -> bool:
    return workflow_id.startswith(f"research-{user_id}-")


def _is_valid_uuid(value: str) -> bool:
    try:
        uuid_module.UUID(value)
        return True
    except (ValueError, TypeError):
        return False


async def get_temporal_client() -> Client:
    import os
    from temporalio.client import Client
    return await Client.connect(
        target_host=os.getenv("TEMPORAL_HOST", "localhost:7233"),
        namespace=os.getenv("TEMPORAL_NAMESPACE", "default"),
    )


@router.get("/reports")
async def list_reports(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """List all reports for the current user: completed jobs with query and timestamps."""
    result = await db.execute(
        select(Job)
        .where(Job.user_id == user.id, Job.status == "completed")
        .order_by(Job.updated_at.desc())
        .limit(100)
    )
    rows = result.scalars().all()
    reports = [
        {
            "id": str(j.id),
            "job_id": str(j.id),
            "query": j.query or "",
            "created_at": j.created_at.isoformat() if j.created_at else None,
            "closed_at": j.updated_at.isoformat() if j.updated_at else None,
        }
        for j in rows
    ]
    return {"reports": reports}


@router.get("/reports/{report_id}")
async def get_report(
    report_id: str,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(get_current_user),
    client: Client = Depends(get_temporal_client),
):
    """Get report by job UUID (from state_history or Temporal) or by legacy Report table id."""
    # Job-based workflow: report_id is job UUID; load from state_history or Temporal
    if _is_valid_uuid(report_id):
        job_result = await db.execute(select(Job).where(Job.id == uuid_module.UUID(report_id), Job.user_id == user.id))
        job = job_result.scalar_one_or_none()
        if job:
            # Prefer state_history for completed jobs (no Temporal query needed)
            try:
                history = await get_state_history(db, report_id, limit=1)
                if history and history[0].get("state"):
                    raw = history[0]["state"]
                    state = raw if isinstance(raw, dict) else {}
                    content = state.get("report") or ""
                    citations = state.get("citations") or []
                    pdf_path = os.path.join(PDF_DIR, f"report_{report_id}.pdf")
                    return {
                        "id": report_id,
                        "job_id": report_id,
                        "query": job.query or "",
                        "content": content,
                        "citations": citations,
                        "pdf_path": pdf_path if os.path.exists(pdf_path) else None,
                        "created_at": job.updated_at.isoformat() if job.updated_at else (job.created_at.isoformat() if job.created_at else ""),
                    }
            except Exception:
                pass
            # Fallback: try Temporal query (e.g. job still running)
            try:
                handle = client.get_workflow_handle(report_id)
                state = await handle.query(ResearchWorkflow.get_current_state)
            except Exception:
                state = None
            if state and isinstance(state, dict):
                content = state.get("report") or ""
                citations = state.get("citations") or []
                pdf_path = os.path.join(PDF_DIR, f"report_{report_id}.pdf")
                return {
                    "id": report_id,
                    "job_id": report_id,
                    "query": job.query or "",
                    "content": content,
                    "citations": citations,
                    "pdf_path": pdf_path if os.path.exists(pdf_path) else None,
                    "created_at": job.updated_at.isoformat() if job.updated_at else (job.created_at.isoformat() if job.created_at else ""),
                }
            raise HTTPException(status_code=404, detail="Report content not available yet")
        # UUID but not user's job: try legacy Report table (report.id != job.id)
        result = await db.execute(
            select(Report).join(Job, Report.job_id == Job.id).where(
                Report.id == uuid_module.UUID(report_id), Job.user_id == user.id
            )
        )
        report = result.scalar_one_or_none()
        if report:
            return {
                "id": str(report.id),
                "job_id": str(report.job_id),
                "query": "",  # legacy Report may not have query on Job
                "content": report.content,
                "citations": report.citations or [],
                "pdf_path": report.pdf_path,
                "created_at": report.created_at.isoformat(),
            }
    # Legacy workflow id (research-...)
    if _is_workflow_id(report_id):
        if not _user_owns_workflow(report_id, str(user.id)):
            raise HTTPException(status_code=404, detail="Report not found")
        try:
            handle = client.get_workflow_handle(report_id)
            state = await handle.query(ResearchWorkflow.get_current_state)
        except Exception as e:
            raise HTTPException(status_code=404, detail=f"Report not found: {e}")
        content = (state or {}).get("report") or ""
        citations = (state or {}).get("citations") or []
        pdf_path = os.path.join(PDF_DIR, f"report_{report_id}.pdf")
        created_at = (state or {}).get("_synced_at")
        return {
            "id": report_id,
            "job_id": report_id,
            "query": "",
            "content": content,
            "citations": citations,
            "pdf_path": pdf_path if os.path.exists(pdf_path) else None,
            "created_at": created_at or (state or {}).get("created_at") or "",
        }
    raise HTTPException(status_code=404, detail="Report not found")


@router.get("/reports/{report_id}/pdf")
async def download_pdf(
    report_id: str,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Download PDF by report UUID or by workflow id (file report_{workflow_id}.pdf)."""
    if _is_workflow_id(report_id):
        if not _user_owns_workflow(report_id, str(user.id)):
            raise HTTPException(status_code=404, detail="PDF not found")
        path = os.path.join(PDF_DIR, f"report_{report_id}.pdf")
        if not os.path.exists(path):
            raise HTTPException(status_code=404, detail="PDF not found")
        return FileResponse(
            path,
            media_type="application/pdf",
            filename=f"report_{report_id}.pdf",
        )
    try:
        uuid_module.UUID(report_id)
    except (ValueError, TypeError):
        raise HTTPException(status_code=404, detail="PDF not found")

    # Job-based workflow: PDF is stored as report_{job_id}.pdf; serve if user owns the job
    report_uuid = uuid_module.UUID(report_id)
    job_result = await db.execute(select(Job).where(Job.id == report_uuid))
    job = job_result.scalar_one_or_none()
    if job and str(job.user_id) == str(user.id):
        path = os.path.join(PDF_DIR, f"report_{report_id}.pdf")
        if os.path.exists(path):
            return FileResponse(
                path,
                media_type="application/pdf",
                filename=f"report_{report_id}.pdf",
            )

    # Fall back to Report table (legacy or other sources)
    result = await db.execute(select(Report).where(Report.id == report_id))
    report = result.scalar_one_or_none()
    if not report or not report.pdf_path:
        raise HTTPException(status_code=404, detail="PDF not found")
    if not os.path.exists(report.pdf_path):
        raise HTTPException(status_code=404, detail="PDF file not found")
    return FileResponse(
        report.pdf_path,
        media_type="application/pdf",
        filename=f"report_{report_id}.pdf",
    )

