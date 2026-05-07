"""Tests for API endpoints."""

import pytest
from httpx import AsyncClient, ASGITransport
from src.main import app


@pytest.mark.asyncio
async def test_health_check():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"


@pytest.mark.asyncio
async def test_root():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "endpoints" in data


@pytest.mark.asyncio
async def test_trace_not_found():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/v1/jobs/nonexistent-id/trace")
        assert response.status_code == 404
        data = response.json()
        assert data["error_code"] == "JOB_NOT_FOUND"


@pytest.mark.asyncio
async def test_submit_query():
    """Test the SSE query endpoint."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/query",
            json={"query": "What is Python?"},
            headers={"Accept": "text/event-stream"},
        )
        assert response.status_code == 200


@pytest.mark.asyncio
async def test_eval_latest():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/v1/eval/latest")
        assert response.status_code == 200
        data = response.json()
        assert "eval_run_id" in data
        assert "categories" in data


@pytest.mark.asyncio
async def test_prompt_review_invalid():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/prompts/review",
            json={
                "rewrite_id": "nonexistent",
                "decision": "invalid_decision",
            },
        )
        assert response.status_code == 400
