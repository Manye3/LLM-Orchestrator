"""Retrieval-Augmented Agent — performs multi-hop reasoning across retrieved chunks.

Single-hop retrieval is NOT sufficient. This agent:
1. Retrieves first set of chunks (hop 1)
2. Reasons over hop-1 chunks to form a follow-up query
3. Retrieves second set of chunks (hop 2)
4. Forms final answer citing which chunk contributed to which part
"""

from __future__ import annotations
import json
import random
from src.agents.base import BaseAgent
from src.agents.llm_client import call_llm
from src.schemas.context import SharedContext, RetrievedChunk
from src.config import settings

# Sample document corpus for RAG
DOCUMENT_CORPUS = [
    {"id": "doc1", "source": "AI_Fundamentals.pdf", "content": "Machine learning is a subset of artificial intelligence that enables systems to learn from data. Supervised learning uses labeled data, while unsupervised learning finds patterns in unlabeled data. Deep learning uses neural networks with multiple layers."},
    {"id": "doc2", "source": "AI_Fundamentals.pdf", "content": "Natural language processing (NLP) enables computers to understand human language. Key tasks include sentiment analysis, named entity recognition, and machine translation. Transformer architectures have revolutionized NLP since 2017."},
    {"id": "doc3", "source": "Climate_Report_2024.pdf", "content": "Global temperatures have risen approximately 1.1°C above pre-industrial levels. The Paris Agreement aims to limit warming to 1.5°C. Carbon emissions from fossil fuels are the primary driver of climate change."},
    {"id": "doc4", "source": "Climate_Report_2024.pdf", "content": "Renewable energy sources including solar and wind now account for 30% of global electricity generation. Battery technology improvements are enabling better energy storage. The transition to clean energy is accelerating."},
    {"id": "doc5", "source": "Python_Best_Practices.md", "content": "Python type hints improve code readability and enable static analysis. Use dataclasses for data containers and Pydantic for validation. Async/await patterns are essential for I/O-bound applications."},
    {"id": "doc6", "source": "Python_Best_Practices.md", "content": "Testing with pytest provides powerful fixtures and parametrization. Code coverage should target 80%+ for production systems. Integration tests complement unit tests for API endpoints."},
    {"id": "doc7", "source": "Economics_Overview.pdf", "content": "Supply and demand curves intersect at the market equilibrium price. Price elasticity measures how demand responds to price changes. Monopolies can set prices above the competitive equilibrium."},
    {"id": "doc8", "source": "Economics_Overview.pdf", "content": "GDP measures the total value of goods and services produced in a country. Inflation erodes purchasing power over time. Central banks use interest rates as a primary monetary policy tool."},
]


def _simple_search(query: str, top_k: int = 2) -> list[dict]:
    """Simple keyword-based search over the document corpus."""
    query_words = set(query.lower().split())
    scored = []
    for doc in DOCUMENT_CORPUS:
        doc_words = set(doc["content"].lower().split())
        overlap = len(query_words & doc_words)
        if overlap > 0:
            score = overlap / max(len(query_words), 1)
            scored.append({**doc, "relevance": round(min(score, 1.0), 3)})
    scored.sort(key=lambda x: x["relevance"], reverse=True)
    return scored[:top_k]


class RetrievalAgent(BaseAgent):
    """Multi-hop RAG agent that retrieves and reasons across multiple chunks."""

    @property
    def agent_id(self) -> str:
        return "retrieval"

    @property
    def max_context_budget(self) -> int:
        return settings.retrieval_budget

    @property
    def system_prompt(self) -> str:
        return (
            "You are a Retrieval-Augmented Agent. You perform MULTI-HOP reasoning:\n"
            "1. First hop: retrieve relevant chunks and analyze them\n"
            "2. Second hop: based on first-hop findings, retrieve additional chunks\n"
            "3. Form a comprehensive answer citing EXACTLY which chunk contributed to which part\n\n"
            "Return JSON with 'answer' (str) and 'chunks_used' (list of {chunk_id, contribution, hop})."
        )

    async def _execute(self, context: SharedContext) -> str:
        """Execute multi-hop retrieval."""
        # ─── Hop 1: Initial retrieval ───
        hop1_chunks = _simple_search(context.original_query, top_k=2)
        for chunk in hop1_chunks:
            context.retrieved_chunks.append(RetrievedChunk(
                chunk_id=chunk["id"],
                content=chunk["content"],
                source=chunk["source"],
                relevance_score=chunk["relevance"],
                hop_number=1,
            ))

        # ─── Hop 2: Follow-up retrieval based on hop 1 ───
        hop1_text = " ".join([c["content"] for c in hop1_chunks])
        # Extract key terms from hop 1 results for second query
        follow_up_query = f"{context.original_query} {hop1_text[:100]}"
        hop2_chunks = _simple_search(follow_up_query, top_k=2)

        # Deduplicate
        existing_ids = {c.chunk_id for c in context.retrieved_chunks}
        for chunk in hop2_chunks:
            if chunk["id"] not in existing_ids:
                context.retrieved_chunks.append(RetrievedChunk(
                    chunk_id=chunk["id"],
                    content=chunk["content"],
                    source=chunk["source"],
                    relevance_score=chunk["relevance"],
                    hop_number=2,
                ))

        # ─── Synthesize with LLM ───
        chunks_text = "\n".join([
            f"[{c.chunk_id} | {c.source} | hop {c.hop_number}]: {c.content}"
            for c in context.retrieved_chunks
        ])

        response = await call_llm(
            system_prompt=self.system_prompt,
            user_prompt=(
                f"Query: {context.original_query}\n\n"
                f"Retrieved chunks:\n{chunks_text}\n\n"
                "Form a multi-hop answer citing specific chunks."
            ),
            response_format="json",
        )

        try:
            data = json.loads(response)
            context.retrieval_answer = data.get("answer", response)
            # Update chunk contributions
            for cu in data.get("chunks_used", []):
                for chunk in context.retrieved_chunks:
                    if chunk.chunk_id == cu.get("chunk_id"):
                        chunk.used_for.append(cu.get("contribution", "general"))
        except (json.JSONDecodeError, KeyError):
            context.retrieval_answer = response

        return response
