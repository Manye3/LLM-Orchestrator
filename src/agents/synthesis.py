"""Synthesis Agent — merges all sub-agent outputs into a final answer.

The synthesis agent:
- Merges outputs from all sub-agents
- Resolves contradictions flagged by the critique agent
- Produces a provenance map linking each sentence to source agent + chunk
"""

from __future__ import annotations
import json
from src.agents.base import BaseAgent
from src.agents.llm_client import call_llm
from src.schemas.context import SharedContext, ProvenanceEntry
from src.config import settings


class SynthesisAgent(BaseAgent):
    """Merges all agent outputs with provenance tracking and contradiction resolution."""

    @property
    def agent_id(self) -> str:
        return "synthesis"

    @property
    def max_context_budget(self) -> int:
        return settings.synthesis_budget

    @property
    def system_prompt(self) -> str:
        return (
            "You are a Synthesis Agent. Your role is to:\n"
            "1. Merge outputs from all sub-agents into a coherent final answer\n"
            "2. Resolve any contradictions flagged by the critique agent\n"
            "3. Create a provenance map: for each sentence in your answer, state "
            "which agent and which source chunk it came from\n\n"
            "Return JSON with:\n"
            "- 'final_answer': the merged answer string\n"
            "- 'provenance': list of {sentence, source_agent, source_chunk}\n"
            "- 'contradictions_resolved': list of resolved contradiction descriptions"
        )

    async def _execute(self, context: SharedContext) -> str:
        """Synthesize all agent outputs."""
        # Gather all inputs for synthesis
        parts = []
        parts.append(f"Original query: {context.original_query}")

        # Sub-tasks from decomposition
        if context.sub_tasks:
            tasks_text = "\n".join([
                f"  - [{st.task_type}] {st.description} (deps: {st.dependencies})"
                for st in context.sub_tasks
            ])
            parts.append(f"Sub-tasks:\n{tasks_text}")

        # Agent outputs
        for agent_id, output in context.agent_outputs.items():
            if agent_id != self.agent_id:
                parts.append(f"--- {agent_id} output ---\n{output[:500]}")

        # Critique results
        if context.critique_results:
            critique_text = []
            for cr in context.critique_results:
                flags = [cs for cs in cr.claim_scores if cs.flagged]
                if flags:
                    for f in flags:
                        critique_text.append(
                            f"  ⚠ [{cr.reviewed_agent_id}] Flagged: '{f.claim_text}' "
                            f"(confidence: {f.confidence}, reason: {f.flag_reason})"
                        )
                if cr.disagreements:
                    critique_text.append(
                        f"  Disagreements with {cr.reviewed_agent_id}: {cr.disagreements}"
                    )
            if critique_text:
                parts.append(f"Critique flags:\n" + "\n".join(critique_text))

        # Retrieved chunks
        if context.retrieved_chunks:
            chunks_text = "\n".join([
                f"  [{c.chunk_id}] from {c.source} (hop {c.hop_number}): {c.content[:100]}..."
                for c in context.retrieved_chunks[:5]
            ])
            parts.append(f"Retrieved chunks:\n{chunks_text}")

        synthesis_input = "\n\n".join(parts)

        response = await call_llm(
            system_prompt=self.system_prompt,
            user_prompt=synthesis_input,
            response_format="json",
        )

        try:
            data = json.loads(response)
            context.synthesis_result = data.get("final_answer", response)

            # Build provenance map
            for p in data.get("provenance", []):
                context.provenance_map.append(ProvenanceEntry(
                    sentence=p.get("sentence", ""),
                    source_agent=p.get("source_agent", "unknown"),
                    source_chunk_id=p.get("source_chunk"),
                ))

            context.contradictions_resolved = data.get("contradictions_resolved", [])

        except (json.JSONDecodeError, KeyError):
            context.synthesis_result = response

        return response
