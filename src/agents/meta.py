"""Meta Agent — self-improving prompt loop.

After each eval run, this agent:
1. Reads failure cases
2. Identifies the worst-performing prompt by dimension
3. Proposes a rewritten prompt with structured diff and justification
4. Stores the proposal (does NOT auto-apply)
"""

from __future__ import annotations
import json
from src.agents.base import BaseAgent
from src.agents.llm_client import call_llm
from src.config import settings


class MetaAgent(BaseAgent):
    """Self-improving meta-agent that proposes prompt rewrites based on eval failures."""

    @property
    def agent_id(self) -> str:
        return "meta"

    @property
    def max_context_budget(self) -> int:
        return settings.meta_budget

    @property
    def system_prompt(self) -> str:
        return (
            "You are a Meta-Agent for self-improvement. Given evaluation failure data:\n"
            "1. Identify which agent's prompt performed worst on which scoring dimension\n"
            "2. Propose a SPECIFIC rewrite of that prompt\n"
            "3. Provide a structured diff (- old / + new lines)\n"
            "4. Justify why this change should improve the score\n\n"
            "Return JSON with: target_agent, target_dimension, original_prompt, "
            "proposed_prompt, diff, justification"
        )

    async def _execute(self, context) -> str:
        """Analyze failures and propose prompt rewrites."""
        response = await call_llm(
            system_prompt=self.system_prompt,
            user_prompt=f"Analyze these eval results and propose a prompt rewrite:\n\n"
                       f"Query: {context.original_query}\n"
                       f"Agent outputs: {json.dumps({k: v[:200] for k, v in context.agent_outputs.items()})}\n",
            response_format="json",
        )
        return response

    async def analyze_eval_failures(self, failure_data: list[dict]) -> dict:
        """Analyze eval failures and return a prompt rewrite proposal.

        Args:
            failure_data: List of dicts with test_case_id, dimension, score, agent_id, prompt.

        Returns:
            Dict with target_agent, target_dimension, original_prompt,
            proposed_prompt, diff, justification.
        """
        failures_text = json.dumps(failure_data, indent=2)

        response = await call_llm(
            system_prompt=self.system_prompt,
            user_prompt=f"Evaluate these failure cases and propose a prompt improvement:\n\n{failures_text}",
            response_format="json",
        )

        try:
            return json.loads(response)
        except json.JSONDecodeError:
            return {
                "target_agent": "unknown",
                "target_dimension": "unknown",
                "original_prompt": "",
                "proposed_prompt": "",
                "diff": "",
                "justification": response,
            }
