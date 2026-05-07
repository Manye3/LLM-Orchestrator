"""Self-reflection tool — reads agent's own previous outputs to identify contradictions.

Failure contract:
- Timeout: Returns status "timeout"
- Empty: Returns status "empty" if no previous outputs exist
- Malformed: Returns status "malformed" if agent_id is missing
"""

from __future__ import annotations
import asyncio
from src.tools.base import BaseTool, ToolFailureContract


class SelfReflectionTool(BaseTool):
    """Allows an agent to re-read its own previous outputs and identify contradictions."""

    @property
    def name(self) -> str:
        return "self_reflection"

    @property
    def description(self) -> str:
        return (
            "Re-read previous agent outputs within this session and identify "
            "contradictions or inconsistencies between them."
        )

    @property
    def failure_contract(self) -> ToolFailureContract:
        return ToolFailureContract(
            on_timeout={"status": "timeout", "output": None, "error_message": "Reflection timed out"},
            on_empty={"status": "empty", "output": None, "error_message": "No previous outputs to reflect on"},
            on_malformed={"status": "malformed", "output": None, "error_message": "agent_id required"},
            timeout_seconds=5.0, max_retries=2)

    async def _execute(self, input_data: dict) -> dict:
        """Analyze previous outputs for contradictions.

        Args:
            input_data: {
                "agent_outputs": dict[str, str],  # agent_id -> output text
                "focus_agent": str (optional),  # specific agent to focus on
            }

        Returns:
            {"contradictions": list[dict], "consistency_score": float}
        """
        agent_outputs = input_data.get("agent_outputs", {})
        focus_agent = input_data.get("focus_agent")

        if not agent_outputs:
            raise LookupError("No previous outputs to analyze")

        if focus_agent and focus_agent not in agent_outputs:
            raise ValueError(f"Agent '{focus_agent}' not found in outputs")

        await asyncio.sleep(0.1)  # Simulate processing

        # Analyze outputs for contradictions
        contradictions = []
        outputs_list = list(agent_outputs.items())

        for i in range(len(outputs_list)):
            for j in range(i + 1, len(outputs_list)):
                agent_a, text_a = outputs_list[i]
                agent_b, text_b = outputs_list[j]

                if focus_agent and focus_agent not in (agent_a, agent_b):
                    continue

                # Simple contradiction detection via keyword overlap analysis
                words_a = set(text_a.lower().split())
                words_b = set(text_b.lower().split())
                overlap = words_a & words_b
                total = words_a | words_b

                if total:
                    agreement = len(overlap) / len(total)
                else:
                    agreement = 0.0

                # Check for negation patterns
                negation_words = {"not", "no", "never", "incorrect", "wrong", "false", "disagree"}
                neg_a = bool(negation_words & words_a)
                neg_b = bool(negation_words & words_b)

                if neg_a != neg_b and agreement > 0.3:
                    contradictions.append({
                        "agent_a": agent_a,
                        "agent_b": agent_b,
                        "type": "negation_conflict",
                        "description": f"Agents '{agent_a}' and '{agent_b}' appear to have conflicting assertions",
                        "agreement_score": round(agreement, 3),
                    })

        consistency = 1.0 - (len(contradictions) * 0.2)
        consistency = max(0.0, min(1.0, consistency))

        return {
            "contradictions": contradictions,
            "consistency_score": round(consistency, 3),
            "agents_analyzed": list(agent_outputs.keys()),
            "total_outputs": len(agent_outputs),
        }
