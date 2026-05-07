"""Base agent interface with budget enforcement and structured logging.

All agents inherit from BaseAgent and implement execute(). The base class
handles budget checking, event logging, and the common execution wrapper.
"""

from __future__ import annotations
import time
import hashlib
import logging
import json
from abc import ABC, abstractmethod
from typing import Optional
from src.schemas.context import SharedContext
from src.context.budget_manager import ContextBudgetManager
from src.config import settings

logger = logging.getLogger(__name__)


class AgentOutput:
    """Standardized output from any agent."""

    def __init__(self, agent_id: str, output: str, metadata: Optional[dict] = None):
        self.agent_id = agent_id
        self.output = output
        self.metadata = metadata or {}
        self.token_count = 0
        self.latency_ms = 0.0


class BaseAgent(ABC):
    """Abstract base class for all agents in the pipeline.

    Subclasses must implement:
    - agent_id: unique identifier
    - max_context_budget: declared token budget
    - _execute: core agent logic
    """

    def __init__(self, budget_manager: ContextBudgetManager):
        self._budget_manager = budget_manager
        self._budget_manager.register_agent(self.agent_id, self.max_context_budget)
        self._event_log: list[dict] = []

    @property
    @abstractmethod
    def agent_id(self) -> str:
        """Unique identifier for this agent."""
        ...

    @property
    @abstractmethod
    def max_context_budget(self) -> int:
        """Maximum token budget this agent can consume."""
        ...

    @property
    def system_prompt(self) -> str:
        """System prompt for this agent. Override in subclasses."""
        return f"You are the {self.agent_id} agent."

    @abstractmethod
    async def _execute(self, context: SharedContext) -> str:
        """Core execution logic. Returns the agent's output text.

        Args:
            context: The shared context object to read from.

        Returns:
            The agent's output as a string.
        """
        ...

    def _hash(self, data) -> str:
        """Generate SHA-256 hash for audit trail."""
        return hashlib.sha256(str(data).encode()).hexdigest()[:16]

    def _log_event(self, event_type: str, payload: dict) -> dict:
        """Log a structured event."""
        event = {
            "agent_id": self.agent_id,
            "event_type": event_type,
            "timestamp": time.time(),
            "payload": payload,
        }
        self._event_log.append(event)
        logger.info(f"Agent event: {event_type}", extra={"agent_id": self.agent_id, **payload})
        return event

    async def execute(self, context: SharedContext) -> AgentOutput:
        """Execute the agent with budget enforcement and logging.

        This is the public entry point. It wraps _execute with:
        1. Budget check before execution
        2. Timing and token counting
        3. Structured event logging
        4. Budget violation detection
        """
        # Check budget before execution
        remaining = self._budget_manager.check_remaining(self.agent_id)
        self._log_event("budget_check", {
            "remaining": remaining,
            "max_budget": self.max_context_budget,
        })

        if remaining <= 0:
            self._log_event("budget_violation", {
                "message": f"Agent {self.agent_id} has no budget remaining",
                "remaining": remaining,
            })
            return AgentOutput(
                agent_id=self.agent_id,
                output="[BUDGET EXHAUSTED — agent cannot execute]",
                metadata={"budget_violation": True},
            )

        # Log start
        start_time = time.time()
        input_hash = self._hash(context.model_dump_json())
        self._log_event("agent_start", {"input_hash": input_hash})

        # Store the prompt used (for reproducibility)
        context.agent_prompts[self.agent_id] = self.system_prompt

        try:
            # Execute core logic
            output_text = await self._execute(context)

            # Track token consumption
            budget_result = self._budget_manager.consume(self.agent_id, output_text)

            latency = (time.time() - start_time) * 1000
            output_hash = self._hash(output_text)

            # Build result
            result = AgentOutput(
                agent_id=self.agent_id,
                output=output_text,
                metadata={
                    "budget": budget_result,
                    "needs_compression": budget_result.get("needs_compression", False),
                },
            )
            result.latency_ms = round(latency, 2)
            result.token_count = budget_result.get("tokens_added", 0)

            # Store output in shared context
            context.agent_outputs[self.agent_id] = output_text

            # Log completion
            self._log_event("agent_complete", {
                "output_hash": output_hash,
                "latency_ms": result.latency_ms,
                "token_count": result.token_count,
                "budget_remaining": budget_result.get("remaining", 0),
                "budget_exceeded": budget_result.get("exceeded", False),
            })

            # Log policy violation if budget exceeded
            if budget_result.get("exceeded"):
                self._log_event("budget_violation", {
                    "message": "Agent exceeded its context budget",
                    "overflow": budget_result.get("overflow_amount", 0),
                })

            return result

        except Exception as e:
            latency = (time.time() - start_time) * 1000
            self._log_event("agent_error", {
                "error": str(e),
                "latency_ms": round(latency, 2),
            })
            return AgentOutput(
                agent_id=self.agent_id,
                output=f"[ERROR: {str(e)}]",
                metadata={"error": str(e)},
            )

    def get_events(self) -> list[dict]:
        """Return all logged events for this agent."""
        return list(self._event_log)
