"""EvalRun and EvalScore ORM models for evaluation pipeline storage."""

import uuid
from datetime import datetime, timezone
from sqlalchemy import Column, String, DateTime, Text, Float, ForeignKey, JSON, Integer
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship
from src.database import Base


class EvalRun(Base):
    """A single evaluation run across all test cases."""

    __tablename__ = "eval_runs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    timestamp = Column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc)
    )
    summary = Column(JSON, nullable=True, comment="Aggregate scores by category and dimension")
    total_cases = Column(Integer, nullable=False, default=0)
    passed_cases = Column(Integer, nullable=False, default=0)
    run_type = Column(
        String(20),
        nullable=False,
        default="full",
        comment="full | rerun_failed",
    )
    prompt_version = Column(String(100), nullable=True, comment="Which prompt set was used")

    # Relationships
    scores = relationship("EvalScore", back_populates="eval_run", order_by="EvalScore.test_case_id")

    def __repr__(self):
        return f"<EvalRun {self.id} cases={self.total_cases}>"


class EvalScore(Base):
    """Individual score for one test case on one dimension — full reproducibility."""

    __tablename__ = "eval_scores"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    eval_run_id = Column(UUID(as_uuid=True), ForeignKey("eval_runs.id"), nullable=False, index=True)
    test_case_id = Column(String(50), nullable=False, index=True)
    test_category = Column(
        String(20),
        nullable=False,
        comment="baseline | ambiguous | adversarial",
    )
    dimension = Column(
        String(50),
        nullable=False,
        comment="correctness | citation_accuracy | contradiction_resolution | "
                "tool_efficiency | budget_compliance | critique_agreement",
    )
    score = Column(Float, nullable=False)
    justification = Column(Text, nullable=False, comment="Human-readable scoring rationale")

    # Full reproducibility data
    raw_prompts = Column(JSON, nullable=True, comment="Exact prompts sent to each agent")
    raw_tool_calls = Column(JSON, nullable=True, comment="Exact tool calls made")
    raw_outputs = Column(JSON, nullable=True, comment="Exact outputs received")
    raw_input = Column(Text, nullable=True, comment="The test query")
    expected_output = Column(Text, nullable=True, comment="Ground truth if available")
    actual_output = Column(Text, nullable=True, comment="System's final answer")

    # Relationships
    eval_run = relationship("EvalRun", back_populates="scores")

    def __repr__(self):
        return f"<EvalScore case={self.test_case_id} dim={self.dimension} score={self.score}>"
