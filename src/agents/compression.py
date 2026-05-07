"""Compression Agent — summarizes context when budget is exceeded.

Compression rules:
- LOSSLESS for structured data (tool outputs, scores, citations)
- LOSSY only for conversational filler
"""

from __future__ import annotations
import json
from src.agents.base import BaseAgent
from src.agents.llm_client import call_llm
from src.config import settings


class CompressionAgent(BaseAgent):
    """Compresses context to fit within budget constraints."""

    @property
    def agent_id(self) -> str:
        return "compression"

    @property
    def max_context_budget(self) -> int:
        return settings.compression_budget

    @property
    def system_prompt(self) -> str:
        return (
            "You are a Context Compression Agent. Summarize the given text while:\n"
            "1. PRESERVING EXACTLY all structured data: tool outputs, scores, "
            "citations, JSON objects, numbers, and references\n"
            "2. Compressing ONLY conversational filler, redundant explanations, "
            "and verbose natural language\n"
            "3. The compressed output must retain all factual content\n\n"
            "Return the compressed text directly."
        )

    async def _execute(self, context) -> str:
        """Compress the context that exceeded budget."""
        # Identify what needs compression
        text_to_compress = ""
        for agent_id, output in context.agent_outputs.items():
            if agent_id != self.agent_id:
                text_to_compress += f"\n[{agent_id}]: {output}"

        if not text_to_compress:
            return "[No content to compress]"

        response = await call_llm(
            system_prompt=self.system_prompt,
            user_prompt=f"Compress this context (preserve all structured data):\n{text_to_compress}",
        )

        return response
