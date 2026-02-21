"""Report endpoints"""

import os
import uuid as uuid_module

from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import FileResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from temporalio.client import Client

from src.database.session import get_db
from src.database.models import Report
from src.api.middleware.auth import get_current_user
from src.database.models import User
from src.workflows.research_workflow import ResearchWorkflow
from temporalio.client import WorkflowExecutionStatus

router = APIRouter()

PDF_DIR = os.getenv("PDF_OUTPUT_DIR", "/tmp")


def _is_workflow_id(value: str) -> bool:
    return value.startswith("research-")


def _user_owns_workflow(workflow_id: str, user_id: str) -> bool:
    return workflow_id.startswith(f"research-{user_id}-")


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
    client: Client = Depends(get_temporal_client),
):
    """List all reports for the current user (completed workflows with ID prefix research-{user_id}-)."""
    prefix = f"research-{user.id}-"
    query = f'WorkflowId STARTS_WITH "{prefix}"'
    reports = []
    try:
        async for execution in client.list_workflows(query=query, limit=100):
            if execution.status != WorkflowExecutionStatus.COMPLETED:
                continue
            close_time = execution.close_time
            start_time = execution.start_time
            created_at = (close_time or start_time).isoformat() if (close_time or start_time) else None
            reports.append({
                "id": execution.id,
                "job_id": execution.id,
                "created_at": created_at,
            })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    reports.sort(key=lambda r: r["created_at"] or "", reverse=True)
    return {"reports": reports}


@router.get("/reports/{report_id}")
async def get_report(
    report_id: str,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(get_current_user),
    client: Client = Depends(get_temporal_client),
):
    """Get report by UUID (from Report table) or by workflow id (from Temporal state)."""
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
        created_at = (state or {}).get("_synced_at")  # optional
        return {
            "id": report_id,
            "job_id": report_id,
            "content": content,
            "citations": citations,
            "pdf_path": pdf_path if os.path.exists(pdf_path) else None,
            "created_at": created_at or (state or {}).get("created_at") or "",
        }
    try:
        uuid_module.UUID(report_id)
    except (ValueError, TypeError):
        raise HTTPException(status_code=404, detail="Report not found")
    result = await db.execute(select(Report).where(Report.id == report_id))
    report = result.scalar_one_or_none()
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")
    return {
        "id": str(report.id),
        "job_id": str(report.job_id),
        "content": report.content,
        "citations": report.citations,
        "pdf_path": report.pdf_path,
        "created_at": report.created_at.isoformat(),
    }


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

