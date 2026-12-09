"""Pydantic schemas for WeldSight-Q API endpoints."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ReviewUpdateRequest(BaseModel):
    status: str = Field(..., pattern="^(pending|approved|rejected|escalated|auto_screened)$")
    reviewer_notes: str = Field(default="", max_length=2000)


class BatchInspectItem(BaseModel):
    filename: str
    status: str
    inspection_id: Optional[str] = None
    decision_state: Optional[str] = None
    displayed_class: Optional[str] = None
    combined_confidence: Optional[float] = None
    quality_label: Optional[str] = None
    error: Optional[str] = None
    report: Optional[Dict[str, Any]] = None


class BatchInspectResponse(BaseModel):
    total_files: int
    succeeded: int
    failed: int
    results: List[BatchInspectItem]
