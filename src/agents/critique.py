"""Critique Agent — reviews every other agent's output with per-claim confidence scoring.

The critique agent:
- Assigns a structured confidence score per claim (not per output)
- Flags SPECIFIC spans of text it disagrees with
- Does NOT flag the output as a whole
"""

from __future__ import annotations
import json
from src.agents.base import BaseAgent
from src.agents.llm_client import call_llm
from src.schemas.context import SharedContext, CritiqueResult, ClaimScore
from src.config import settings


class CritiqueAgent(BaseAgent):
    """Reviews all agent outputs with per-claim confidence scoring."""

    @property
    def agent_id(self) -> str:
        return "critique"

    @property
    def max_context_budget(self) -> int:
        return settings.critique_budget

    @property
    def system_prompt(self) -> str:
        return (
            "You are a Critique Agent. Review the output of other agents and:\n"
            "1. Identify individual claims in each output\n"
            "2. Assign a confidence score (0.0-1.0) to each claim\n"
            "3. Flag SPECIFIC text spans you disagree with (not the whole output)\n"
            "4. Provide reasons for any flags\n\n"
            "Return JSON with 'reviews' (list of {agent_id, claim_scores: [{claim, "
            "confidence, flagged, flag_reason}], overall_confidence, disagreements})."
        )

    async def _execute(self, context: SharedContext) -> str:
        """Critique all agent outputs."""
        # Gather outputs to review
        outputs_to_review = {
            agent_id: output
            for agent_id, output in context.agent_outputs.items()
            if agent_id != self.agent_id  # Don't critique yourself
        }

        if not outputs_to_review:
            return json.dumps({"reviews": [], "note": "No outputs to critique"})

        outputs_text = "\n\n".join([
            f"--- {agent_id} ---\n{output}"
            for agent_id, output in outputs_to_review.items()
        ])

        response = await call_llm(
            system_prompt=self.system_prompt,
            user_prompt=(
                f"Original query: {context.original_query}\n\n"
                f"Agent outputs to review:\n{outputs_text}\n\n"
                "Provide per-claim confidence scores and flag disagreements."
            ),
            response_format="json",
        )

        try:
            data = json.loads(response)

            # Parse critique results from the response
            if "reviews" in data:
                for review in data["reviews"]:
                    critique = CritiqueResult(
                        reviewed_agent_id=review.get("agent_id", "unknown"),
                        overall_confidence=review.get("overall_confidence", 0.5),
                        disagreements=review.get("disagreements", []),
                    )
                    for cs in review.get("claim_scores", []):
                        critique.claim_scores.append(ClaimScore(
                            claim_text=cs.get("claim", ""),
                            confidence=cs.get("confidence", 0.5),
                            flagged=cs.get("flagged", False),
                            flag_reason=cs.get("flag_reason"),
                        ))
                    context.critique_results.append(critique)
            else:
                # Handle flat response from mock
                claim_scores_raw = data.get("claim_scores", [])
                critique = CritiqueResult(
                    reviewed_agent_id="all",
                    overall_confidence=data.get("overall_confidence", 0.5),
                    disagreements=data.get("disagreements", []),
                )
                for cs in claim_scores_raw:
                    critique.claim_scores.append(ClaimScore(
                        claim_text=cs.get("claim", ""),
                        confidence=cs.get("confidence", 0.5),
                        flagged=cs.get("flagged", False),
                        flag_reason=cs.get("flag_reason"),
                    ))
                context.critique_results.append(critique)

        except (json.JSONDecodeError, KeyError) as e:
            # Store raw response if parsing fails
            context.critique_results.append(CritiqueResult(
                reviewed_agent_id="parse_error",
                overall_confidence=0.0,
                disagreements=[f"Failed to parse critique: {e}"],
            ))

        return response
