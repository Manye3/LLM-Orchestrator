"""SSE event emitter — streams agent pipeline events to clients.

All agent outputs are streamed token by token via Server-Sent Events.
The client sees: which agent is writing, tool calls in flight, and budget status.
"""

from __future__ import annotations
import json
import asyncio
from typing import AsyncGenerator
from datetime import datetime


async def format_sse_event(event: dict) -> str:
    """Format a pipeline event as an SSE-compatible string.

    SSE format:
        event: <event_type>
        data: <json_payload>
        \\n\\n
    """
    event_type = event.get("event_type", "message")
    data = {
        "agent_id": event.get("agent_id"),
        "timestamp": datetime.now().isoformat(),
        "data": event.get("data", {}),
    }
    return f"event: {event_type}\ndata: {json.dumps(data)}\n\n"


async def stream_pipeline_events(
    orchestrator,
    query: str,
    job_id: str,
) -> AsyncGenerator[str, None]:
    """Stream pipeline execution events as SSE.

    Args:
        orchestrator: The Orchestrator instance.
        query: The user query.
        job_id: The job ID for tracking.

    Yields:
        SSE-formatted strings.
    """
    # Send initial connection event
    yield f"event: connected\ndata: {json.dumps({'job_id': job_id})}\n\n"

    try:
        async for event in orchestrator.process_query(query):
            sse_str = await format_sse_event(event)
            yield sse_str

            # Small delay for client processing
            await asyncio.sleep(0.01)

    except Exception as e:
        error_event = {
            "event_type": "error",
            "agent_id": "orchestrator",
            "data": {"error": str(e), "job_id": job_id},
        }
        yield await format_sse_event(error_event)

    # Send done signal
    yield f"event: stream_end\ndata: {json.dumps({'job_id': job_id})}\n\n"
