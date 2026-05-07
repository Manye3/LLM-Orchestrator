"""Celery worker for background job processing.

Processes agent jobs asynchronously so the API server remains responsive.
"""

from __future__ import annotations
import asyncio
import logging
from celery import Celery
from src.config import settings

logger = logging.getLogger(__name__)

celery_app = Celery(
    "orchestrator",
    broker=settings.redis_url,
    backend=settings.redis_url,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
)


def run_async(coro):
    """Helper to run async code in Celery's sync context."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


@celery_app.task(name="process_query", bind=True, max_retries=2)
def process_query_task(self, job_id: str, query: str):
    """Process a query through the multi-agent pipeline asynchronously.

    This task is dispatched by the API server when a query is submitted.
    The SSE endpoint handles real-time streaming; this task handles
    background processing for non-streaming consumers.
    """
    logger.info(f"Processing job {job_id}: {query[:50]}...")

    try:
        from src.agents.orchestrator import Orchestrator

        orchestrator = Orchestrator()

        async def run_pipeline():
            events = []
            final_output = None
            async for event in orchestrator.process_query(query):
                events.append(event)
                if event.get("event_type") == "done":
                    final_output = event["data"].get("final_output")
            return {"events": events, "final_output": final_output}

        result = run_async(run_pipeline())
        logger.info(f"Job {job_id} completed successfully")
        return {
            "job_id": job_id,
            "status": "completed",
            "final_output": result["final_output"],
            "event_count": len(result["events"]),
        }

    except Exception as e:
        logger.error(f"Job {job_id} failed: {e}")
        raise self.retry(exc=e, countdown=5)


@celery_app.task(name="run_evaluation_task")
def run_evaluation_task():
    """Run the full evaluation pipeline as a background task."""
    logger.info("Starting background evaluation run")

    try:
        from src.evaluation.harness import run_evaluation

        result = run_async(run_evaluation())
        logger.info(
            f"Eval complete: {result.passed_cases}/{result.total_cases} passed"
        )
        return {
            "run_id": result.run_id,
            "total_cases": result.total_cases,
            "passed_cases": result.passed_cases,
            "summary": result.summary,
        }

    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        raise
