"""SSE event schemas for real-time streaming."""

from __future__ import annotations
from typing import Optional
from pydantic import BaseModel, Field
from datetime import datetime


class SSEEvent(BaseModel):
    """Base SSE event sent to the client during pipeline execution."""

    event_type: str = Field(
        description="agent_start | agent_token | agent_complete | tool_call_start | "
                    "tool_call_complete | budget_update | routing_decision | error | done"
    )
    agent_id: Optional[str] = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now())
    data: dict = Field(default_factory=dict)


class AgentStartEvent(SSEEvent):
    """Emitted when an agent begins execution."""

    event_type: str = "agent_start"
    agent_id: str
    data: dict = Field(default_factory=lambda: {"message": "Agent started"})


class AgentTokenEvent(SSEEvent):
    """Emitted for each token produced by an agent (streaming)."""

    event_type: str = "agent_token"
    agent_id: str
    data: dict = Field(description="Contains 'token' key with the text chunk")


class AgentCompleteEvent(SSEEvent):
    """Emitted when an agent finishes execution."""

    event_type: str = "agent_complete"
    agent_id: str
    data: dict = Field(description="Contains 'output', 'latency_ms', 'token_count'")


class ToolCallEvent(SSEEvent):
    """Emitted for tool call start/complete."""

    event_type: str = "tool_call_start"
    agent_id: str
    data: dict = Field(description="Contains 'tool_name', 'input', optionally 'output'")


class BudgetUpdateEvent(SSEEvent):
    """Emitted when context budget changes."""

    event_type: str = "budget_update"
    agent_id: str
    data: dict = Field(description="Contains 'consumed', 'remaining', 'max_budget'")
