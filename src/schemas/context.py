"""SharedContext — the central data object that mediates all inter-agent communication.

All agents read from and write to this object. Agents NEVER call each other directly.
The orchestrator controls all handoffs through SharedContext mutations.
"""

from __future__ import annotations
from typing import Optional
from pydantic import BaseModel, Field
import uuid


class SubTask(BaseModel):
    """A typed sub-task produced by the decomposition agent."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    description: str
    task_type: str = Field(description="Type: factual | analytical | creative | retrieval | code")
    dependencies: list[str] = Field(
        default_factory=list,
        description="IDs of sub-tasks that must complete before this one",
    )
    status: str = Field(default="pending", description="pending | in_progress | completed | failed")
    result: Optional[str] = None


class RetrievedChunk(BaseModel):
    """A document chunk retrieved by the RAG agent with source metadata."""

    chunk_id: str
    content: str
    source: str = Field(description="Document name or URL")
    relevance_score: float = Field(ge=0.0, le=1.0)
    hop_number: int = Field(description="1 for first hop, 2 for second hop, etc.")
    used_for: list[str] = Field(
        default_factory=list,
        description="Which parts of the answer this chunk contributed to",
    )


class ClaimScore(BaseModel):
    """Per-claim confidence score from the critique agent."""

    claim_text: str
    confidence: float = Field(ge=0.0, le=1.0)
    flagged: bool = False
    flag_reason: Optional[str] = None
    span_start: Optional[int] = None
    span_end: Optional[int] = None


class CritiqueResult(BaseModel):
    """Full critique output for one agent's response."""

    reviewed_agent_id: str
    claim_scores: list[ClaimScore] = Field(default_factory=list)
    overall_confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    disagreements: list[str] = Field(
        default_factory=list,
        description="Specific spans the critique agent disagrees with",
    )


class ProvenanceEntry(BaseModel):
    """Maps a sentence in the final output to its source agent and chunk."""

    sentence: str
    source_agent: str
    source_chunk_id: Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)


class ToolCallRecord(BaseModel):
    """Log of a single tool invocation with full audit trail."""

    tool_name: str
    input_data: dict
    output_data: Optional[dict] = None
    latency_ms: float = 0.0
    status: str = Field(description="success | timeout | empty | malformed | rejected")
    retry_number: int = 0
    agent_accepted: bool = True
    error_message: Optional[str] = None


class BudgetStatus(BaseModel):
    """Token budget state for an agent."""

    agent_id: str
    max_budget: int
    consumed: int = 0
    remaining: int = 0
    violations: list[str] = Field(default_factory=list)


class SharedContext(BaseModel):
    """The shared context object that all agents read from and write to.

    This is the ONLY way agents communicate. The orchestrator mediates
    all mutations to this object.
    """

    job_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    original_query: str = ""

    # Decomposition
    sub_tasks: list[SubTask] = Field(default_factory=list)
    dependency_graph: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Adjacency list: task_id -> [dependent_task_ids]",
    )

    # Retrieval
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    retrieval_answer: Optional[str] = None

    # Agent outputs
    agent_outputs: dict[str, str] = Field(
        default_factory=dict,
        description="agent_id -> raw output text",
    )
    agent_prompts: dict[str, str] = Field(
        default_factory=dict,
        description="agent_id -> exact prompt used (for reproducibility)",
    )

    # Critique
    critique_results: list[CritiqueResult] = Field(default_factory=list)

    # Synthesis
    synthesis_result: Optional[str] = None
    provenance_map: list[ProvenanceEntry] = Field(default_factory=list)
    contradictions_resolved: list[str] = Field(default_factory=list)

    # Tool calls
    tool_call_log: list[ToolCallRecord] = Field(default_factory=list)

    # Budget tracking
    budget_status: dict[str, BudgetStatus] = Field(default_factory=dict)

    # Routing decisions
    routing_plan: Optional[dict] = None
    routing_justification: Optional[str] = None
