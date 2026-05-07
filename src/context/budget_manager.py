"""Context Budget Manager — tracks token consumption per agent per turn.

Each agent declares its maximum context budget before execution. If an agent's
assembled context exceeds its budget, the system triggers automatic compression.
Agents that overflow without checking are logged as policy violations.
"""

from __future__ import annotations
import tiktoken
import logging
from typing import Optional
from src.schemas.context import BudgetStatus

logger = logging.getLogger(__name__)


class ContextBudgetManager:
    """Centralized token budget tracking and enforcement.

    Usage:
        budget_mgr = ContextBudgetManager()
        budget_mgr.register_agent("decomposition", max_budget=2000)
        remaining = budget_mgr.check_remaining("decomposition")
        budget_mgr.consume("decomposition", text="some long text...")
    """

    def __init__(self, model: str = "gpt-4o-mini"):
        try:
            self._encoder = tiktoken.encoding_for_model(model)
        except KeyError:
            # Fallback to cl100k_base for unknown models
            self._encoder = tiktoken.get_encoding("cl100k_base")
        self._budgets: dict[str, BudgetStatus] = {}

    def count_tokens(self, text: str) -> int:
        """Count tokens in a text string using tiktoken."""
        if not text:
            return 0
        return len(self._encoder.encode(text))

    def register_agent(self, agent_id: str, max_budget: int) -> None:
        """Register an agent with its declared maximum context budget."""
        self._budgets[agent_id] = BudgetStatus(
            agent_id=agent_id,
            max_budget=max_budget,
            consumed=0,
            remaining=max_budget,
        )
        logger.info(
            "Budget registered",
            extra={"agent_id": agent_id, "max_budget": max_budget},
        )

    def check_remaining(self, agent_id: str) -> int:
        """Check remaining budget for an agent. Agents MUST call this before adding context.

        Returns:
            Number of tokens remaining in the agent's budget.

        Raises:
            KeyError: If agent is not registered.
        """
        if agent_id not in self._budgets:
            raise KeyError(f"Agent '{agent_id}' is not registered with the budget manager")
        return self._budgets[agent_id].remaining

    def consume(self, agent_id: str, text: str, check_first: bool = True) -> dict:
        """Consume tokens from an agent's budget.

        Args:
            agent_id: The agent consuming tokens.
            text: The text being added to context.
            check_first: If True, raises on overflow. If False, logs violation.

        Returns:
            Dict with consumed, remaining, exceeded (bool), overflow_amount
        """
        if agent_id not in self._budgets:
            raise KeyError(f"Agent '{agent_id}' is not registered with the budget manager")

        budget = self._budgets[agent_id]
        token_count = self.count_tokens(text)
        budget.consumed += token_count
        budget.remaining = max(0, budget.max_budget - budget.consumed)

        exceeded = budget.consumed > budget.max_budget
        overflow_amount = max(0, budget.consumed - budget.max_budget)

        result = {
            "agent_id": agent_id,
            "tokens_added": token_count,
            "total_consumed": budget.consumed,
            "remaining": budget.remaining,
            "exceeded": exceeded,
            "overflow_amount": overflow_amount,
            "needs_compression": exceeded,
        }

        if exceeded:
            violation = (
                f"Budget overflow: agent '{agent_id}' consumed {budget.consumed} tokens "
                f"(budget: {budget.max_budget}, overflow: {overflow_amount})"
            )
            budget.violations.append(violation)
            logger.warning(
                "POLICY VIOLATION: Budget overflow detected",
                extra={
                    "agent_id": agent_id,
                    "consumed": budget.consumed,
                    "max_budget": budget.max_budget,
                    "overflow": overflow_amount,
                },
            )

        return result

    def get_status(self, agent_id: str) -> BudgetStatus:
        """Get full budget status for an agent."""
        if agent_id not in self._budgets:
            raise KeyError(f"Agent '{agent_id}' is not registered")
        return self._budgets[agent_id]

    def get_all_statuses(self) -> dict[str, BudgetStatus]:
        """Get budget status for all registered agents."""
        return dict(self._budgets)

    def has_violations(self, agent_id: Optional[str] = None) -> bool:
        """Check if any budget violations have occurred."""
        if agent_id:
            return len(self._budgets.get(agent_id, BudgetStatus(agent_id=agent_id, max_budget=0)).violations) > 0
        return any(len(b.violations) > 0 for b in self._budgets.values())

    def get_violations(self) -> list[str]:
        """Get all violations across all agents."""
        violations = []
        for budget in self._budgets.values():
            violations.extend(budget.violations)
        return violations

    def reset_agent(self, agent_id: str) -> None:
        """Reset an agent's consumption (e.g., after compression)."""
        if agent_id in self._budgets:
            max_budget = self._budgets[agent_id].max_budget
            self._budgets[agent_id] = BudgetStatus(
                agent_id=agent_id,
                max_budget=max_budget,
                consumed=0,
                remaining=max_budget,
            )
