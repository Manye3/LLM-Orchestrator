"""PromptRewrite ORM model for the self-improving prompt loop."""

import uuid
from datetime import datetime, timezone
from sqlalchemy import Column, String, DateTime, Text, JSON
from sqlalchemy.dialects.postgresql import UUID
from src.database import Base


class PromptRewrite(Base):
    """A proposed prompt rewrite from the meta-agent.

    The self-improving loop identifies the worst-performing prompt after each
    eval run, proposes a rewrite, and stores it here. Human approval is required
    before the rewrite takes effect.
    """

    __tablename__ = "prompt_rewrites"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    agent_id = Column(String(50), nullable=False, index=True)
    dimension = Column(
        String(50),
        nullable=False,
        comment="The scoring dimension this rewrite targets",
    )
    original_prompt = Column(Text, nullable=False)
    proposed_prompt = Column(Text, nullable=False)
    diff = Column(Text, nullable=False, comment="Structured diff of original vs proposed")
    justification = Column(
        Text, nullable=False, comment="Meta-agent's rationale for the change"
    )
    status = Column(
        String(20),
        nullable=False,
        default="pending",
        comment="pending | approved | rejected",
    )
    performance_delta = Column(
        JSON,
        nullable=True,
        comment="Score changes after applying this rewrite",
    )
    eval_run_id = Column(
        UUID(as_uuid=True),
        nullable=True,
        comment="The eval run that triggered this rewrite",
    )
    created_at = Column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc)
    )
    reviewed_at = Column(DateTime(timezone=True), nullable=True)
    reviewed_by = Column(String(100), nullable=True, comment="Identifier of reviewer")

    def __repr__(self):
        return f"<PromptRewrite agent={self.agent_id} status={self.status}>"
