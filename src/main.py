"""FastAPI application entry point.

Multi-Agent LLM Orchestration and Evaluation System.
"""

from __future__ import annotations
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from src.config import settings
from src.database import init_db
from src.api.router import router
from src.logging_config.structured import setup_logging


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle — setup on start, cleanup on shutdown."""
    setup_logging(settings.log_level)
    logger = logging.getLogger(__name__)
    logger.info("Starting Multi-Agent LLM Orchestration System")
    logger.info(f"Mock LLM mode: {settings.mock_llm}")
    logger.info(f"Model: {settings.model_name}")

    # Initialize database tables
    try:
        await init_db()
        logger.info("Database initialized successfully")
    except Exception as e:
        logger.warning(f"Database init skipped (may not be available): {e}")

    yield

    logger.info("Shutting down Multi-Agent LLM Orchestration System")


app = FastAPI(
    title="Multi-Agent LLM Orchestration System",
    description=(
        "A production-grade multi-agent system with dynamic routing, "
        "self-improving evaluation, tool orchestration, and real-time streaming. "
        "Built with FastAPI, PostgreSQL, and Server-Sent Events."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Catch-all error handler with structured response."""
    logging.getLogger(__name__).error(f"Unhandled error: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error_code": "INTERNAL_ERROR",
            "message": str(exc),
            "job_id": None,
        },
    )


# Include API router
app.include_router(router)


# Health check
@app.get("/health", tags=["System"])
async def health_check():
    """Health check endpoint for container orchestration."""
    return {
        "status": "healthy",
        "mock_llm": settings.mock_llm,
        "model": settings.model_name,
    }


@app.get("/", tags=["System"])
async def root():
    """Root endpoint with system info."""
    return {
        "name": "Multi-Agent LLM Orchestration System",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": {
            "query": "POST /api/v1/query",
            "trace": "GET /api/v1/jobs/{job_id}/trace",
            "eval_latest": "GET /api/v1/eval/latest",
            "prompt_review": "POST /api/v1/prompts/review",
            "rerun_failed": "POST /api/v1/eval/rerun-failed",
        },
    }
