"""Tests for the context budget manager."""

import pytest
from src.context.budget_manager import ContextBudgetManager


class TestContextBudgetManager:
    """Test suite for ContextBudgetManager."""

    def setup_method(self):
        self.mgr = ContextBudgetManager()

    def test_register_agent(self):
        self.mgr.register_agent("test_agent", 1000)
        status = self.mgr.get_status("test_agent")
        assert status.max_budget == 1000
        assert status.consumed == 0
        assert status.remaining == 1000

    def test_check_remaining(self):
        self.mgr.register_agent("test_agent", 1000)
        remaining = self.mgr.check_remaining("test_agent")
        assert remaining == 1000

    def test_check_remaining_unregistered(self):
        with pytest.raises(KeyError):
            self.mgr.check_remaining("unknown_agent")

    def test_consume_tokens(self):
        self.mgr.register_agent("test_agent", 1000)
        result = self.mgr.consume("test_agent", "Hello world")
        assert result["tokens_added"] > 0
        assert result["total_consumed"] > 0
        assert result["exceeded"] is False

    def test_budget_overflow_detection(self):
        self.mgr.register_agent("test_agent", 10)  # Very small budget
        result = self.mgr.consume("test_agent", "This is a much longer text that should exceed the tiny budget")
        assert result["exceeded"] is True
        assert result["overflow_amount"] > 0
        assert result["needs_compression"] is True

    def test_policy_violation_logging(self):
        self.mgr.register_agent("test_agent", 10)
        self.mgr.consume("test_agent", "Overflow text that is definitely too long for 10 tokens")
        assert self.mgr.has_violations("test_agent") is True
        violations = self.mgr.get_violations()
        assert len(violations) > 0

    def test_reset_agent(self):
        self.mgr.register_agent("test_agent", 1000)
        self.mgr.consume("test_agent", "Some text")
        self.mgr.reset_agent("test_agent")
        status = self.mgr.get_status("test_agent")
        assert status.consumed == 0
        assert status.remaining == 1000

    def test_count_tokens(self):
        count = self.mgr.count_tokens("Hello, world!")
        assert count > 0
        assert isinstance(count, int)

    def test_count_empty_tokens(self):
        count = self.mgr.count_tokens("")
        assert count == 0
