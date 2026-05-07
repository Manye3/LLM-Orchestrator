"""Tests for tools with failure contracts."""

import pytest
import asyncio
from src.tools.web_search import WebSearchTool
from src.tools.code_executor import CodeExecutorTool
from src.tools.data_lookup import DataLookupTool
from src.tools.self_reflection import SelfReflectionTool


class TestWebSearchTool:
    def setup_method(self):
        self.tool = WebSearchTool()

    @pytest.mark.asyncio
    async def test_successful_search(self):
        results = await self.tool.execute_with_retry({"query": "python programming"})
        assert len(results) >= 1
        assert results[-1].status == "success"
        assert results[-1].output["total"] > 0

    @pytest.mark.asyncio
    async def test_malformed_input(self):
        results = await self.tool.execute_with_retry({"query": ""})
        assert results[-1].status == "malformed"

    @pytest.mark.asyncio
    async def test_default_results(self):
        results = await self.tool.execute_with_retry({"query": "some random topic"})
        assert results[-1].status == "success"


class TestCodeExecutorTool:
    def setup_method(self):
        self.tool = CodeExecutorTool()

    @pytest.mark.asyncio
    async def test_successful_execution(self):
        results = await self.tool.execute_with_retry({"code": "print('hello world')"})
        assert len(results) >= 1
        last = results[-1]
        assert last.status == "success"
        assert "hello world" in last.output["stdout"]

    @pytest.mark.asyncio
    async def test_syntax_error(self):
        results = await self.tool.execute_with_retry({"code": "def ("})
        assert results[-1].status == "malformed"

    @pytest.mark.asyncio
    async def test_security_block(self):
        results = await self.tool.execute_with_retry({"code": "import os\nos.system('ls')"})
        assert results[-1].status == "malformed"


class TestDataLookupTool:
    def setup_method(self):
        self.tool = DataLookupTool()

    @pytest.mark.asyncio
    async def test_list_products(self):
        results = await self.tool.execute_with_retry({"query": "show all products"})
        assert results[-1].status == "success"
        assert results[-1].output["row_count"] > 0

    @pytest.mark.asyncio
    async def test_count_query(self):
        results = await self.tool.execute_with_retry({"query": "how many employees"})
        assert results[-1].status == "success"

    @pytest.mark.asyncio
    async def test_malformed_query(self):
        results = await self.tool.execute_with_retry({"query": "ab"})
        assert results[-1].status == "malformed"


class TestSelfReflectionTool:
    def setup_method(self):
        self.tool = SelfReflectionTool()

    @pytest.mark.asyncio
    async def test_no_contradictions(self):
        results = await self.tool.execute_with_retry({
            "agent_outputs": {
                "agent1": "The sky is blue",
                "agent2": "The sky appears blue",
            }
        })
        assert results[-1].status == "success"

    @pytest.mark.asyncio
    async def test_empty_outputs(self):
        results = await self.tool.execute_with_retry({"agent_outputs": {}})
        assert results[-1].status == "empty"
