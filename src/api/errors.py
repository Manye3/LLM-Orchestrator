"""Standardized error responses with machine-readable codes."""

from __future__ import annotations
from typing import Optional
from fastapi import HTTPException
from src.schemas.api import ErrorResponse


class APIError(HTTPException):
    """Custom HTTP exception with structured error response."""

    def __init__(self, status_code: int, error_code: str, message: str,
                 job_id: Optional[str] = None):
        self.error_response = ErrorResponse(
            error_code=error_code,
            message=message,
            job_id=job_id,
        )
        super().__init__(
            status_code=status_code,
            detail=self.error_response.model_dump(),
        )


# Common errors
JOB_NOT_FOUND = lambda job_id: APIError(404, "JOB_NOT_FOUND", f"Job {job_id} not found", job_id)
EVAL_NOT_FOUND = APIError(404, "EVAL_NOT_FOUND", "No evaluation runs found")
REWRITE_NOT_FOUND = lambda rid: APIError(404, "REWRITE_NOT_FOUND", f"Rewrite {rid} not found")
INVALID_DECISION = APIError(400, "INVALID_DECISION", "Decision must be 'approved' or 'rejected'")
QUERY_TOO_SHORT = APIError(400, "QUERY_TOO_SHORT", "Query must be at least 1 character")
INTERNAL_ERROR = lambda msg: APIError(500, "INTERNAL_ERROR", msg)
EVAL_IN_PROGRESS = APIError(409, "EVAL_IN_PROGRESS", "An evaluation is already running")
NO_FAILED_CASES = APIError(404, "NO_FAILED_CASES", "No failed cases to re-evaluate")
