"""Pydantic schemas for WeldSight-Q API endpoints."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, model_validator


class ReviewUpdateRequest(BaseModel):
    human_review_status: Optional[str] = Field(
        default=None,
        pattern="^(pending|approved|rejected|escalated|auto_screened)$",
    )
    status: Optional[str] = Field(
        default=None,
        pattern="^(pending|approved|rejected|escalated|auto_screened)$",
    )
    reviewer_name: str = Field(default="", max_length=120)
    reviewer_decision: str = Field(default="", max_length=120)
    reviewer_notes: str = Field(default="", max_length=2000)

    @model_validator(mode="after")
    def _resolve_status(self) -> "ReviewUpdateRequest":
        effective = self.human_review_status or self.status
        if not effective:
            raise ValueError("Either 'human_review_status' or 'status' must be provided.")
        self.human_review_status = effective
        return self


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
