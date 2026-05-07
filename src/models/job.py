"""Job and JobEvent ORM models for tracking pipeline execution."""

import uuid
from datetime import datetime, timezone
from sqlalchemy import (
    Column, String, DateTime, Text, Float, Integer, ForeignKey, JSON
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship
from src.database import Base


class Job(Base):
    """Represents a single query processing job through the multi-agent pipeline."""

    __tablename__ = "jobs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    query = Column(Text, nullable=False)
    status = Column(
        String(20),
        nullable=False,
        default="pending",
        comment="pending | processing | completed | failed",
    )
    created_at = Column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc)
    )
    completed_at = Column(DateTime(timezone=True), nullable=True)
    final_output = Column(Text, nullable=True)
    provenance_map = Column(JSON, nullable=True, comment="Sentence-level source attribution")
    error_message = Column(Text, nullable=True)

    # Relationships
    events = relationship("JobEvent", back_populates="job", order_by="JobEvent.timestamp")

    def __repr__(self):
        return f"<Job {self.id} status={self.status}>"


class JobEvent(Base):
    """Structured log entry for every event in a job's lifecycle.

    This is the core observability table — every agent decision, tool call,
    and handoff is recorded here with a consistent schema.
    """

    __tablename__ = "job_events"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    job_id = Column(UUID(as_uuid=True), ForeignKey("jobs.id"), nullable=False, index=True)
    agent_id = Column(String(50), nullable=False, index=True)
    event_type = Column(
        String(50),
        nullable=False,
        comment="routing_decision | agent_start | agent_complete | tool_call | "
                "tool_result | budget_check | budget_violation | compression | error",
    )
    input_hash = Column(String(64), nullable=True, comment="SHA-256 of input payload")
    output_hash = Column(String(64), nullable=True, comment="SHA-256 of output payload")
    latency_ms = Column(Float, nullable=True)
    token_count = Column(Integer, nullable=True)
    policy_violations = Column(JSON, nullable=True, comment="List of violation descriptions")
    payload = Column(JSON, nullable=True, comment="Full event data for reproducibility")
    timestamp = Column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc)
    )

    # Relationships
    job = relationship("Job", back_populates="events")

    def __repr__(self):
        return f"<JobEvent {self.event_type} agent={self.agent_id}>"
