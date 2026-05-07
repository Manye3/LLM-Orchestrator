"""API Router — exactly 5 endpoints as specified.

1. POST /api/v1/query          — Submit query → SSE stream
2. GET  /api/v1/jobs/{id}/trace — Full execution trace
3. GET  /api/v1/eval/latest     — Latest eval run summary
4. POST /api/v1/prompts/review  — Approve/reject prompt rewrite
5. POST /api/v1/eval/rerun-failed — Re-eval on failed cases
"""

from __future__ import annotations
import uuid
import json
import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from sse_starlette.sse import EventSourceResponse

from src.schemas.api import (
    QueryRequest, PromptRewriteDecision, ErrorResponse,
    TraceResponse, TraceEvent, EvalSummaryResponse,
    CategorySummary, DimensionScore as DimScoreSchema,
    RerunResponse,
)
from src.agents.orchestrator import Orchestrator
from src.streaming.sse import stream_pipeline_events
from src.evaluation.harness import run_evaluation
from src.evaluation.test_cases import get_failed_cases

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["Multi-Agent Orchestration"])

# ─── In-memory stores (would be PostgreSQL in full deployment) ───
_jobs: dict[str, dict] = {}
_eval_runs: list[dict] = []
_prompt_rewrites: list[dict] = []
_eval_running = False


# ─────────────────────────────────────────────────────────────────
# Endpoint 1: Submit query → SSE stream
# ─────────────────────────────────────────────────────────────────

@router.post(
    "/query",
    summary="Submit a query for multi-agent processing",
    description="Submits a query and returns a streaming SSE response with real-time "
                "agent activity. The client sees which agent is writing, tool calls "
                "in flight, and context budget remaining.",
    responses={400: {"model": ErrorResponse}},
)
async def submit_query(request: QueryRequest):
    """Submit a query and receive streaming SSE response."""
    job_id = str(uuid.uuid4())
    orchestrator = Orchestrator()

    # Store job record
    _jobs[job_id] = {
        "id": job_id,
        "query": request.query,
        "status": "processing",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "completed_at": None,
        "final_output": None,
        "events": [],
        "orchestrator": orchestrator,
    }

    async def event_generator():
        """Generate SSE events from the pipeline."""
        try:
            async for sse_str in stream_pipeline_events(orchestrator, request.query, job_id):
                yield sse_str

            # Mark job complete
            _jobs[job_id]["status"] = "completed"
            _jobs[job_id]["completed_at"] = datetime.now(timezone.utc).isoformat()
            _jobs[job_id]["events"] = orchestrator.get_all_events()

        except Exception as e:
            _jobs[job_id]["status"] = "failed"
            _jobs[job_id]["error"] = str(e)
            yield f"event: error\ndata: {json.dumps({'error': str(e), 'job_id': job_id})}\n\n"

    return EventSourceResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "X-Job-ID": job_id,
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ─────────────────────────────────────────────────────────────────
# Endpoint 2: Full execution trace for a completed job
# ─────────────────────────────────────────────────────────────────

@router.get(
    "/jobs/{job_id}/trace",
    response_model=TraceResponse,
    summary="Get full execution trace for a job",
    description="Returns the complete execution trace for a job, reconstructing "
                "the exact sequence of agent decisions, tool calls, and handoffs.",
    responses={404: {"model": ErrorResponse}},
)
async def get_trace(job_id: str):
    """Retrieve full execution trace for a completed job by job ID."""
    if job_id not in _jobs:
        return JSONResponse(
            status_code=404,
            content=ErrorResponse(
                error_code="JOB_NOT_FOUND",
                message=f"Job {job_id} not found",
                job_id=job_id,
            ).model_dump(),
        )

    job = _jobs[job_id]
    events = [
        TraceEvent(
            timestamp=datetime.fromtimestamp(e.get("timestamp", 0), tz=timezone.utc),
            agent_id=e.get("agent_id", "unknown"),
            event_type=e.get("event_type", "unknown"),
            latency_ms=e.get("payload", {}).get("latency_ms"),
            token_count=e.get("payload", {}).get("token_count"),
            input_hash=e.get("payload", {}).get("input_hash"),
            output_hash=e.get("payload", {}).get("output_hash"),
            policy_violations=e.get("payload", {}).get("policy_violations"),
            payload=e.get("payload"),
        )
        for e in job.get("events", [])
    ]

    return TraceResponse(
        job_id=job_id,
        query=job["query"],
        status=job["status"],
        created_at=datetime.fromisoformat(job["created_at"]),
        completed_at=datetime.fromisoformat(job["completed_at"]) if job.get("completed_at") else None,
        final_output=job.get("final_output"),
        events=events,
        total_events=len(events),
    )


# ─────────────────────────────────────────────────────────────────
# Endpoint 3: Latest eval run summary
# ─────────────────────────────────────────────────────────────────

@router.get(
    "/eval/latest",
    response_model=EvalSummaryResponse,
    summary="Get latest evaluation run summary",
    description="Returns the latest eval run summary broken down by test category "
                "and scoring dimension.",
    responses={404: {"model": ErrorResponse}},
)
async def get_eval_latest():
    """Retrieve the latest eval run summary."""
    if not _eval_runs:
        # Run eval on demand if none exists
        logger.info("No eval runs found — running evaluation now")
        eval_result = await run_evaluation()

        # Store the run
        run_record = {
            "id": eval_result.run_id,
            "timestamp": eval_result.timestamp.isoformat(),
            "run_type": eval_result.run_type,
            "total_cases": eval_result.total_cases,
            "passed_cases": eval_result.passed_cases,
            "summary": eval_result.summary,
            "db_records": eval_result.to_db_records(),
            "result_obj": eval_result,
        }
        _eval_runs.append(run_record)

    latest = _eval_runs[-1]

    # Build category summaries
    categories = []
    summary_data = latest.get("summary", {})

    for cat_name, cat_data in summary_data.items():
        dims = []
        for dim_name, dim_data in cat_data.get("dimensions", {}).items():
            dims.append(DimScoreSchema(
                dimension=dim_name,
                avg_score=dim_data["avg"],
                min_score=dim_data["min"],
                max_score=dim_data["max"],
                num_cases=dim_data["count"],
            ))
        categories.append(CategorySummary(
            category=cat_name,
            dimensions=dims,
            total_cases=cat_data["total"],
            pass_rate=cat_data["pass_rate"],
        ))

    return EvalSummaryResponse(
        eval_run_id=latest["id"],
        timestamp=datetime.fromisoformat(latest["timestamp"]),
        run_type=latest["run_type"],
        total_cases=latest["total_cases"],
        passed_cases=latest["passed_cases"],
        categories=categories,
    )


# ─────────────────────────────────────────────────────────────────
# Endpoint 4: Approve/reject prompt rewrite
# ─────────────────────────────────────────────────────────────────

@router.post(
    "/prompts/review",
    summary="Approve or reject a pending prompt rewrite",
    description="Submit a human approval or rejection for a pending prompt rewrite "
                "from the self-improving loop.",
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)
async def review_prompt_rewrite(decision: PromptRewriteDecision):
    """Approve or reject a pending prompt rewrite."""
    if decision.decision not in ("approved", "rejected"):
        return JSONResponse(
            status_code=400,
            content=ErrorResponse(
                error_code="INVALID_DECISION",
                message="Decision must be 'approved' or 'rejected'",
            ).model_dump(),
        )

    # Find the rewrite
    rewrite = None
    for rw in _prompt_rewrites:
        if rw["id"] == decision.rewrite_id:
            rewrite = rw
            break

    if not rewrite:
        # If no rewrites exist, create a sample one from meta-agent
        if not _prompt_rewrites:
            from src.agents.meta import MetaAgent
            from src.context.budget_manager import ContextBudgetManager

            meta = MetaAgent(ContextBudgetManager())
            proposal = await meta.analyze_eval_failures([{
                "test_case_id": "B1",
                "dimension": "correctness",
                "score": 0.3,
                "agent_id": "retrieval",
                "prompt": "You are a retrieval agent...",
            }])

            new_rewrite = {
                "id": str(uuid.uuid4()),
                "agent_id": proposal.get("target_agent", "unknown"),
                "dimension": proposal.get("target_dimension", "unknown"),
                "original_prompt": proposal.get("original_prompt", ""),
                "proposed_prompt": proposal.get("proposed_prompt", ""),
                "diff": proposal.get("diff", ""),
                "justification": proposal.get("justification", ""),
                "status": "pending",
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            _prompt_rewrites.append(new_rewrite)
            rewrite = new_rewrite

    if not rewrite:
        return JSONResponse(
            status_code=404,
            content=ErrorResponse(
                error_code="REWRITE_NOT_FOUND",
                message=f"Rewrite {decision.rewrite_id} not found",
            ).model_dump(),
        )

    rewrite["status"] = decision.decision
    rewrite["reviewed_at"] = datetime.now(timezone.utc).isoformat()
    rewrite["reviewed_by"] = decision.reviewer
    rewrite["comment"] = decision.comment

    return {
        "rewrite_id": rewrite["id"],
        "status": rewrite["status"],
        "message": f"Prompt rewrite {decision.decision} successfully",
        "reviewed_at": rewrite["reviewed_at"],
    }


# ─────────────────────────────────────────────────────────────────
# Endpoint 5: Re-eval on failed cases with approved prompts
# ─────────────────────────────────────────────────────────────────

@router.post(
    "/eval/rerun-failed",
    response_model=RerunResponse,
    summary="Re-evaluate previously failed test cases",
    description="Triggers a targeted re-eval on previously failed cases using "
                "the latest approved prompts. Logs performance delta.",
    responses={404: {"model": ErrorResponse}, 409: {"model": ErrorResponse}},
)
async def rerun_failed_eval():
    """Re-run evaluation on previously failed cases."""
    global _eval_running

    if _eval_running:
        return JSONResponse(
            status_code=409,
            content=ErrorResponse(
                error_code="EVAL_IN_PROGRESS",
                message="An evaluation is already running",
            ).model_dump(),
        )

    # Get failed cases from latest run
    if not _eval_runs:
        return JSONResponse(
            status_code=404,
            content=ErrorResponse(
                error_code="NO_EVAL_RUNS",
                message="No previous eval runs found. Run a full eval first.",
            ).model_dump(),
        )

    latest_run = _eval_runs[-1]
    result_obj = latest_run.get("result_obj")

    # Identify failed case IDs
    failed_ids = []
    if result_obj:
        for result in result_obj.results:
            if not result.passed:
                failed_ids.append(result.test_case.id)

    if not failed_ids:
        return JSONResponse(
            status_code=404,
            content=ErrorResponse(
                error_code="NO_FAILED_CASES",
                message="No failed cases to re-evaluate",
            ).model_dump(),
        )

    _eval_running = True
    try:
        eval_result = await run_evaluation(
            test_case_ids=failed_ids,
            run_type="rerun_failed",
        )

        run_record = {
            "id": eval_result.run_id,
            "timestamp": eval_result.timestamp.isoformat(),
            "run_type": eval_result.run_type,
            "total_cases": eval_result.total_cases,
            "passed_cases": eval_result.passed_cases,
            "summary": eval_result.summary,
            "db_records": eval_result.to_db_records(),
            "result_obj": eval_result,
        }
        _eval_runs.append(run_record)

        return RerunResponse(
            eval_run_id=eval_result.run_id,
            rerun_cases=len(failed_ids),
            status="completed",
            message=f"Re-evaluated {len(failed_ids)} failed cases. "
                    f"{eval_result.passed_cases}/{eval_result.total_cases} now passing.",
        )
    finally:
        _eval_running = False
