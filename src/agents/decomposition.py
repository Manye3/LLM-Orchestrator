"""Decomposition Agent — breaks ambiguous queries into typed sub-tasks with dependency graphs.

Dependent sub-tasks do not execute until their dependencies resolve.
Outputs a DAG of sub-tasks with explicit types and dependency relationships.
"""

from __future__ import annotations
import json
from src.agents.base import BaseAgent
from src.agents.llm_client import call_llm
from src.schemas.context import SharedContext, SubTask
from src.config import settings


class DecompositionAgent(BaseAgent):
    """Decomposes queries into typed sub-tasks with dependency DAGs."""

    @property
    def agent_id(self) -> str:
        return "decomposition"

    @property
    def max_context_budget(self) -> int:
        return settings.decomposition_budget

    @property
    def system_prompt(self) -> str:
        return (
            "You are a Decomposition Agent. Your role is to break down complex or "
            "ambiguous queries into a set of typed sub-tasks with explicit dependency "
            "relationships.\n\n"
            "For each sub-task, specify:\n"
            "- id: unique short identifier (e.g., t1, t2)\n"
            "- description: what needs to be done\n"
            "- task_type: one of [factual, analytical, creative, retrieval, code]\n"
            "- dependencies: list of sub-task IDs that must complete first\n\n"
            "Return a JSON object with 'sub_tasks' (list) and 'dependency_graph' "
            "(adjacency list: task_id -> [dependency_ids]).\n"
            "Ensure the graph is a valid DAG (no cycles)."
        )

    async def _execute(self, context: SharedContext) -> str:
        """Decompose the query into sub-tasks."""
        response = await call_llm(
            system_prompt=self.system_prompt,
            user_prompt=f"Decompose this query into sub-tasks:\n\n{context.original_query}",
            response_format="json",
        )

        try:
            data = json.loads(response)
            sub_tasks = []
            for st in data.get("sub_tasks", []):
                sub_tasks.append(SubTask(
                    id=st.get("id", ""),
                    description=st.get("description", ""),
                    task_type=st.get("task_type", "factual"),
                    dependencies=st.get("dependencies", []),
                ))

            context.sub_tasks = sub_tasks
            context.dependency_graph = data.get("dependency_graph", {})

            # Validate DAG — topological sort
            self._validate_dag(context.dependency_graph)

        except (json.JSONDecodeError, KeyError) as e:
            return f"[Decomposition failed to parse LLM output: {e}]. Raw: {response[:200]}"

        return response

    def _validate_dag(self, graph: dict[str, list[str]]) -> list[str]:
        """Topological sort to validate no cycles exist."""
        in_degree = {node: 0 for node in graph}
        for node, deps in graph.items():
            for dep in deps:
                if dep not in in_degree:
                    in_degree[dep] = 0
                in_degree[node] = in_degree.get(node, 0)

        # Count incoming edges
        for node, deps in graph.items():
            for dep in deps:
                pass  # deps are what this node depends ON
            in_degree[node] = len(deps)

        queue = [n for n, d in in_degree.items() if d == 0]
        order = []

        while queue:
            node = queue.pop(0)
            order.append(node)
            for other, deps in graph.items():
                if node in deps:
                    in_degree[other] -= 1
                    if in_degree[other] == 0:
                        queue.append(other)

        if len(order) != len(in_degree):
            raise ValueError("Dependency graph contains cycles — invalid DAG")

        return order
