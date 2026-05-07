"""API request/response schemas with machine-readable error codes."""

from __future__ import annotations
from typing import Optional
from pydantic import BaseModel, Field
from datetime import datetime


# ─── Requests ───

class QueryRequest(BaseModel):
    """POST /api/v1/query — submit a query for multi-agent processing."""

    query: str = Field(min_length=1, max_length=5000, description="The user query")


class PromptRewriteDecision(BaseModel):
    """POST /api/v1/prompts/review — approve or reject a pending prompt rewrite."""

    rewrite_id: str = Field(description="UUID of the prompt rewrite to review")
    decision: str = Field(description="approved | rejected")
    reviewer: str = Field(default="human", description="Identifier of the reviewer")
    comment: Optional[str] = None


# ─── Responses ───

class ErrorResponse(BaseModel):
    """Standardized error response with machine-readable code."""

    error_code: str = Field(description="Machine-readable error code (e.g., JOB_NOT_FOUND)")
    message: str = Field(description="Human-readable error message")
    job_id: Optional[str] = Field(default=None, description="Associated job ID if applicable")


class JobCreatedResponse(BaseModel):
    """Response when a query job is successfully created."""

    job_id: str
    status: str = "processing"
    stream_url: str = Field(description="SSE endpoint URL for real-time updates")


class TraceEvent(BaseModel):
    """A single event in the execution trace."""

    timestamp: datetime
    agent_id: str
    event_type: str
    latency_ms: Optional[float] = None
    token_count: Optional[int] = None
    input_hash: Optional[str] = None
    output_hash: Optional[str] = None
    policy_violations: Optional[list[str]] = None
    payload: Optional[dict] = None


class TraceResponse(BaseModel):
    """GET /api/v1/jobs/{job_id}/trace — full execution trace."""

    job_id: str
    query: str
    status: str
    created_at: datetime
    completed_at: Optional[datetime] = None
    final_output: Optional[str] = None
    provenance_map: Optional[list[dict]] = None
    events: list[TraceEvent] = Field(default_factory=list)
    total_events: int = 0


class DimensionScore(BaseModel):
    """Aggregated score for one dimension across a category."""

    dimension: str
    avg_score: float
    min_score: float
    max_score: float
    num_cases: int


class CategorySummary(BaseModel):
    """Scores for one test category (baseline/ambiguous/adversarial)."""

    category: str
    dimensions: list[DimensionScore]
    total_cases: int
    pass_rate: float


class EvalSummaryResponse(BaseModel):
    """GET /api/v1/eval/latest — latest eval run summary."""

    eval_run_id: str
    timestamp: datetime
    run_type: str
    total_cases: int
    passed_cases: int
    categories: list[CategorySummary]
    prompt_version: Optional[str] = None


class RerunResponse(BaseModel):
    """POST /api/v1/eval/rerun-failed — result of re-eval on failed cases."""

    eval_run_id: str
    rerun_cases: int
    status: str = "started"
    message: str
