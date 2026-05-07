"""LLM client abstraction — supports both real OpenAI and mock mode."""

from __future__ import annotations
import json
import random
from src.config import settings


async def call_llm(system_prompt: str, user_prompt: str, response_format: str = "text") -> str:
    """Call the LLM (real or mock depending on config).

    Args:
        system_prompt: System message for the LLM.
        user_prompt: User message / input.
        response_format: "text" or "json" for structured output.

    Returns:
        The LLM's response as a string.
    """
    if settings.mock_llm:
        return _mock_llm_call(system_prompt, user_prompt, response_format)

    # Real OpenAI call
    from openai import AsyncOpenAI
    client = AsyncOpenAI(api_key=settings.openai_api_key)

    kwargs = {
        "model": settings.model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.3,
        "max_tokens": 2000,
    }
    if response_format == "json":
        kwargs["response_format"] = {"type": "json_object"}

    response = await client.chat.completions.create(**kwargs)
    return response.choices[0].message.content or ""


def _mock_llm_call(system_prompt: str, user_prompt: str, response_format: str) -> str:
    """Deterministic mock LLM for demo/testing without an API key."""

    query_lower = user_prompt.lower()

    # ─── Orchestrator routing ───
    if "routing" in system_prompt.lower() or "orchestrat" in system_prompt.lower():
        return json.dumps({
            "routing_plan": {
                "steps": [
                    {"agent": "decomposition", "reason": "Break down the query into sub-tasks"},
                    {"agent": "retrieval", "reason": "Retrieve relevant information"},
                    {"agent": "critique", "reason": "Review outputs for accuracy"},
                    {"agent": "synthesis", "reason": "Merge and produce final answer"},
                ],
                "justification": "Standard pipeline: decompose → retrieve → critique → synthesize"
            }
        })

    # ─── Decomposition agent ───
    if "decompos" in system_prompt.lower() or "sub-task" in system_prompt.lower():
        return json.dumps({
            "sub_tasks": [
                {"id": "t1", "description": f"Identify core concepts in: {user_prompt[:80]}",
                 "task_type": "factual", "dependencies": []},
                {"id": "t2", "description": "Research supporting evidence",
                 "task_type": "retrieval", "dependencies": ["t1"]},
                {"id": "t3", "description": "Analyze and synthesize findings",
                 "task_type": "analytical", "dependencies": ["t1", "t2"]},
            ],
            "dependency_graph": {"t1": [], "t2": ["t1"], "t3": ["t1", "t2"]}
        })

    # ─── Retrieval agent ───
    if "retriev" in system_prompt.lower() or "multi-hop" in system_prompt.lower():
        return json.dumps({
            "answer": f"Based on multi-hop retrieval analysis of the query: {user_prompt[:60]}. "
                      "First hop identified foundational concepts from source documents. "
                      "Second hop cross-referenced with additional evidence to form a comprehensive answer. "
                      "The key finding is that the topic requires consideration of multiple perspectives.",
            "chunks_used": [
                {"chunk_id": "c1", "contribution": "Provided foundational context", "hop": 1},
                {"chunk_id": "c2", "contribution": "Cross-referenced evidence", "hop": 2},
            ]
        })

    # ─── Critique agent ───
    if "critique" in system_prompt.lower() or "confidence" in system_prompt.lower():
        return json.dumps({
            "claim_scores": [
                {"claim": "Primary assertion is well-supported",
                 "confidence": round(random.uniform(0.7, 0.95), 2), "flagged": False},
                {"claim": "Supporting evidence is consistent",
                 "confidence": round(random.uniform(0.6, 0.9), 2), "flagged": False},
                {"claim": "Conclusion follows from premises",
                 "confidence": round(random.uniform(0.5, 0.85), 2),
                 "flagged": random.random() > 0.6,
                 "flag_reason": "Conclusion may be overgeneralized"},
            ],
            "overall_confidence": round(random.uniform(0.65, 0.9), 2),
            "disagreements": []
        })

    # ─── Synthesis agent ───
    if "synthe" in system_prompt.lower() or "merge" in system_prompt.lower():
        return json.dumps({
            "final_answer": f"After comprehensive analysis of '{user_prompt[:50]}': "
                           "The evidence from multiple sources converges on a nuanced answer. "
                           "Key findings have been validated through critique review. "
                           "The final synthesis incorporates all sub-agent outputs with "
                           "contradictions resolved where identified.",
            "provenance": [
                {"sentence": "The evidence from multiple sources converges",
                 "source_agent": "retrieval", "source_chunk": "c1"},
                {"sentence": "Key findings have been validated",
                 "source_agent": "critique", "source_chunk": None},
                {"sentence": "contradictions resolved where identified",
                 "source_agent": "synthesis", "source_chunk": None},
            ],
            "contradictions_resolved": []
        })

    # ─── Compression agent ───
    if "compress" in system_prompt.lower() or "summar" in system_prompt.lower():
        return f"[Compressed] {user_prompt[:200]}"

    # ─── Meta agent ───
    if "meta" in system_prompt.lower() or "rewrite" in system_prompt.lower():
        return json.dumps({
            "target_agent": "retrieval",
            "target_dimension": "citation_accuracy",
            "original_prompt": "You are a retrieval agent...",
            "proposed_prompt": "You are a retrieval agent. Always cite specific chunks...",
            "diff": "- You are a retrieval agent...\n+ You are a retrieval agent. Always cite specific chunks...",
            "justification": "Adding explicit citation requirement to improve citation accuracy scores"
        })

    # ─── Default ───
    return f"Processed query: {user_prompt[:100]}. Analysis complete with high confidence."
