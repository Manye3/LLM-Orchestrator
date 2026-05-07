"""Web search stub tool — returns structured results with source URLs and relevance scores.

Failure contract:
- Timeout (>5s): Returns empty results with status "timeout"
- Empty results: Returns status "empty" with suggestion to broaden query
- Malformed input: Returns status "malformed" if query is empty or too short
"""

from __future__ import annotations
import asyncio
import random
from src.tools.base import BaseTool, ToolFailureContract

# Simulated search index for deterministic results
SEARCH_INDEX = {
    "python": [
        {"url": "https://docs.python.org/3/", "title": "Python 3 Documentation", "snippet": "Python is a programming language that lets you work quickly and integrate systems more effectively.", "relevance": 0.95},
        {"url": "https://realpython.com/", "title": "Real Python Tutorials", "snippet": "Learn Python programming with step-by-step tutorials covering fundamentals, web dev, data science, and more.", "relevance": 0.88},
    ],
    "machine learning": [
        {"url": "https://scikit-learn.org/", "title": "scikit-learn: Machine Learning in Python", "snippet": "Simple and efficient tools for predictive data analysis, built on NumPy, SciPy, and matplotlib.", "relevance": 0.92},
        {"url": "https://pytorch.org/", "title": "PyTorch", "snippet": "An open source machine learning framework that accelerates the path from research prototyping to production.", "relevance": 0.90},
    ],
    "climate change": [
        {"url": "https://climate.nasa.gov/", "title": "NASA Climate Change", "snippet": "Vital signs of the planet: global climate change data, evidence, causes, effects and solutions.", "relevance": 0.96},
        {"url": "https://www.ipcc.ch/", "title": "IPCC — Intergovernmental Panel on Climate Change", "snippet": "The IPCC provides regular assessments of the scientific basis of climate change.", "relevance": 0.94},
    ],
    "quantum computing": [
        {"url": "https://quantum-computing.ibm.com/", "title": "IBM Quantum", "snippet": "Build quantum applications and experiments with IBM's quantum computing services.", "relevance": 0.91},
        {"url": "https://ai.googleblog.com/quantum", "title": "Google Quantum AI", "snippet": "Advancing the state of the art in quantum computing and developing tools for researchers.", "relevance": 0.89},
    ],
    "default": [
        {"url": "https://en.wikipedia.org/", "title": "Wikipedia", "snippet": "The free encyclopedia that anyone can edit.", "relevance": 0.70},
        {"url": "https://www.britannica.com/", "title": "Britannica", "snippet": "Trusted source of information for over 250 years.", "relevance": 0.65},
    ],
}


class WebSearchTool(BaseTool):
    """Simulates web search returning structured results."""

    @property
    def name(self) -> str:
        return "web_search"

    @property
    def description(self) -> str:
        return (
            "Search the web for information. Returns structured results with "
            "source URLs, titles, snippets, and relevance scores."
        )

    @property
    def failure_contract(self) -> ToolFailureContract:
        return ToolFailureContract(
            on_timeout={
                "status": "timeout",
                "output": [],
                "error_message": "Web search timed out after 5 seconds",
            },
            on_empty={
                "status": "empty",
                "output": [],
                "error_message": "No results found. Try broadening your query.",
            },
            on_malformed={
                "status": "malformed",
                "output": None,
                "error_message": "Query must be a non-empty string of at least 2 characters",
            },
            timeout_seconds=5.0,
            max_retries=2,
        )

    async def _execute(self, input_data: dict) -> dict:
        """Execute web search.

        Args:
            input_data: {"query": str, "max_results": int}

        Returns:
            {"results": [{"url", "title", "snippet", "relevance"}], "total": int}
        """
        query = input_data.get("query", "")
        max_results = input_data.get("max_results", 5)

        # Validate input
        if not query or len(query.strip()) < 2:
            raise ValueError("Query must be a non-empty string of at least 2 characters")

        # Simulate latency
        await asyncio.sleep(random.uniform(0.1, 0.3))

        # Simulate timeout for specific test queries
        if "FORCE_TIMEOUT" in query:
            await asyncio.sleep(6)
            raise TimeoutError("Search timed out")

        # Simulate empty results
        if "FORCE_EMPTY" in query:
            raise LookupError("No results")

        # Find matching results
        query_lower = query.lower()
        results = []
        for key, entries in SEARCH_INDEX.items():
            if key in query_lower:
                results.extend(entries)

        # Fall back to default results
        if not results:
            results = SEARCH_INDEX["default"]

        # Add slight relevance variation
        for r in results:
            r["relevance"] = round(r["relevance"] + random.uniform(-0.05, 0.05), 3)
            r["relevance"] = max(0.0, min(1.0, r["relevance"]))

        results = sorted(results, key=lambda x: x["relevance"], reverse=True)[:max_results]

        return {"results": results, "total": len(results), "query": query}
