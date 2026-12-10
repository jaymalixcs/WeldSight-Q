"""FastAPI routes for WeldSight-Q."""

from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, PlainTextResponse

from backend.api.schemas import BatchInspectItem, BatchInspectResponse, ReviewUpdateRequest
from backend.preprocessing.pipelines import ImageIngestionError, validate_inspection_id
from backend.reporting.report_service import InspectionReportService

router = APIRouter(prefix="/api", tags=["WeldSight-Q"])


def _get_service(request: Request):
    return request.app.state.weldsight_service


def _validate_id_or_400(inspection_id: str) -> str:
    try:
        return validate_inspection_id(inspection_id)
    except ImageIngestionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/health")
def health(request: Request):
    svc = _get_service(request)
    return {
        "status": "ok",
        "models_loaded": all(m["loaded"] for m in svc.get_models_status()["models"]),
        "patch_contract": svc.patch_contract,
    }


@router.post("/inspect")
async def inspect_single(
    request: Request,
    file: UploadFile = File(...),
    include_gradcam: bool = Query(default=True),
    include_segmentation: bool = Query(default=True),
    include_stability: bool = Query(default=True),
):
    svc = _get_service(request)
    raw_bytes = await file.read()
    try:
        report = svc.inspect_bytes(
            raw_bytes=raw_bytes,
            filename=file.filename or "upload.png",
            include_gradcam=include_gradcam,
            include_segmentation=include_segmentation,
            include_stability=include_stability,
        )
        return report
    except ImageIngestionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inspection pipeline error: {exc}") from exc


@router.post("/inspect/batch", response_model=BatchInspectResponse)
async def inspect_batch(
    request: Request,
    files: List[UploadFile] = File(...),
    include_gradcam: bool = Query(default=True),
    include_segmentation: bool = Query(default=True),
    include_stability: bool = Query(default=True),
):
    svc = _get_service(request)
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    items: List[BatchInspectItem] = []
    succeeded = 0
    failed = 0
    for f in files:
        raw = await f.read()
        fname = f.filename or "upload.png"
        try:
            rep = svc.inspect_bytes(
                raw_bytes=raw,
                filename=fname,
                include_gradcam=include_gradcam,
                include_segmentation=include_segmentation,
                include_stability=include_stability,
            )
            succeeded += 1
            items.append(
                BatchInspectItem(
                    filename=fname,
                    status="ok",
                    inspection_id=rep["inspection_id"],
                    decision_state=rep["qgse_decision"]["decision_state"],
                    displayed_class=rep["qgse_decision"]["displayed_class"],
                    combined_confidence=rep["qgse_decision"]["combined_confidence"],
                    quality_label=rep["quality"]["quality_label"],
                    report=rep,
                )
            )
        except Exception as exc:
            failed += 1
            items.append(
                BatchInspectItem(
                    filename=fname,
                    status="error",
                    error=str(exc),
                )
            )

    return BatchInspectResponse(
        total_files=len(files),
        succeeded=succeeded,
        failed=failed,
        results=items,
    )


# Registered BEFORE /inspection/{inspection_id} so 'history' is not treated as an ID
@router.get("/inspection/history")
def inspection_history(
    request: Request,
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    decision_state: Optional[str] = Query(default=None),
    quality_label: Optional[str] = Query(default=None),
    review_status: Optional[str] = Query(default=None),
    predicted_defect: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    date_from: Optional[str] = Query(default=None),
    date_to: Optional[str] = Query(default=None),
    sort_by: str = Query(default="timestamp_utc"),
    sort_dir: str = Query(default="desc"),
):
    svc = _get_service(request)
    return svc.repo.list_history(
        limit=limit,
        offset=offset,
        decision_state=decision_state,
        quality_label=quality_label,
        review_status=review_status,
        predicted_defect=predicted_defect,
        search=search,
        date_from=date_from,
        date_to=date_to,
        sort_by=sort_by,
        sort_dir=sort_dir,
    )


@router.get("/inspection/{inspection_id}")
def get_inspection(request: Request, inspection_id: str):
    safe_id = _validate_id_or_400(inspection_id)
    svc = _get_service(request)
    rec = svc.repo.get_inspection(safe_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Inspection '{safe_id}' not found.")
    return rec


@router.get("/inspection/{inspection_id}/report")
def export_inspection_report(
    request: Request,
    inspection_id: str,
    format: str = Query(default="json", pattern="^(json|markdown|html)$"),
):
    safe_id = _validate_id_or_400(inspection_id)
    svc = _get_service(request)
    rec = svc.repo.get_inspection(safe_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Inspection '{safe_id}' not found.")
    if format == "markdown":
        return PlainTextResponse(
            InspectionReportService.render_markdown(rec),
            media_type="text/markdown",
            headers={"Content-Disposition": f"attachment; filename={safe_id}.md"},
        )
    if format == "html":
        return HTMLResponse(
            InspectionReportService.render_html(rec),
            headers={"Content-Disposition": f"inline; filename={safe_id}.html"},
        )
    return rec


@router.patch("/inspection/{inspection_id}/review")
def update_inspection_review(
    request: Request,
    inspection_id: str,
    body: ReviewUpdateRequest,
):
    safe_id = _validate_id_or_400(inspection_id)
    svc = _get_service(request)
    updated = svc.repo.update_review_status(
        inspection_id=safe_id,
        status=body.human_review_status or "pending",
        reviewer_notes=body.reviewer_notes,
        reviewer_name=body.reviewer_name,
        reviewer_decision=body.reviewer_decision,
    )
    if not updated:
        raise HTTPException(status_code=404, detail=f"Inspection '{safe_id}' not found.")
    return svc.repo.get_inspection(safe_id)


@router.get("/models/status")
def models_status(request: Request):
    svc = _get_service(request)
    return svc.get_models_status()


@router.get("/models/compare")
def models_compare(request: Request):
    svc = _get_service(request)
    return svc.get_model_comparison()


@router.get("/analytics/summary")
def analytics_summary(request: Request):
    svc = _get_service(request)
    return svc.get_analytics_summary()


@router.get("/config")
def get_system_config(request: Request):
    svc = _get_service(request)
    return svc.cfg
