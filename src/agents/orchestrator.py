"""Master Orchestrator — dynamically routes queries through sub-agents.

The orchestrator:
- Decides at RUNTIME which agents to invoke, in what order, with what budget
- Routing decisions are made via structured reasoning (LLM) and logged
- Does NOT follow a hardcoded chain
- Mediates ALL handoffs through SharedContext
- Handles tool failures with explicit fallback logic
"""

from __future__ import annotations
import json
import time
import logging
from typing import AsyncGenerator
from src.agents.base import BaseAgent, AgentOutput
from src.agents.llm_client import call_llm
from src.agents.decomposition import DecompositionAgent
from src.agents.retrieval import RetrievalAgent
from src.agents.critique import CritiqueAgent
from src.agents.synthesis import SynthesisAgent
from src.agents.compression import CompressionAgent
from src.schemas.context import SharedContext, ToolCallRecord
from src.context.budget_manager import ContextBudgetManager
from src.tools.web_search import WebSearchTool
from src.tools.code_executor import CodeExecutorTool
from src.tools.data_lookup import DataLookupTool
from src.tools.self_reflection import SelfReflectionTool
from src.config import settings

logger = logging.getLogger(__name__)


class Orchestrator:
    """Master orchestrator that dynamically routes queries through the agent pipeline."""

    def __init__(self):
        self.budget_manager = ContextBudgetManager()

        # Initialize agents
        self.agents = {
            "decomposition": DecompositionAgent(self.budget_manager),
            "retrieval": RetrievalAgent(self.budget_manager),
            "critique": CritiqueAgent(self.budget_manager),
            "synthesis": SynthesisAgent(self.budget_manager),
            "compression": CompressionAgent(self.budget_manager),
        }

        # Initialize tools
        self.tools = {
            "web_search": WebSearchTool(),
            "code_executor": CodeExecutorTool(),
            "data_lookup": DataLookupTool(),
            "self_reflection": SelfReflectionTool(),
        }

        self.event_log: list[dict] = []

    def _log(self, event_type: str, data: dict):
        """Log an orchestrator event."""
        event = {"agent_id": "orchestrator", "event_type": event_type,
                 "timestamp": time.time(), "payload": data}
        self.event_log.append(event)
        logger.info(f"Orchestrator: {event_type}", extra=data)

    async def _determine_routing(self, query: str) -> dict:
        """Use LLM to determine dynamic routing plan."""
        routing_prompt = (
            "You are the Master Orchestrator. Given a user query, decide:\n"
            "1. Which agents to invoke (from: decomposition, retrieval, critique, synthesis)\n"
            "2. In what order\n"
            "3. Which tools might be needed\n"
            "4. Budget allocation rationale\n\n"
            "Return JSON with 'routing_plan' containing 'steps' (list of "
            "{agent, reason}) and 'justification'."
        )

        response = await call_llm(
            system_prompt=routing_prompt,
            user_prompt=f"Plan the routing for this query:\n{query}",
            response_format="json",
        )

        try:
            return json.loads(response)
        except json.JSONDecodeError:
            # Fallback to default routing
            return {
                "routing_plan": {
                    "steps": [
                        {"agent": "decomposition", "reason": "Break down the query"},
                        {"agent": "retrieval", "reason": "Retrieve information"},
                        {"agent": "critique", "reason": "Review outputs"},
                        {"agent": "synthesis", "reason": "Produce final answer"},
                    ],
                    "justification": "Default routing: decompose → retrieve → critique → synthesize"
                }
            }

    async def _execute_tool(self, tool_name: str, input_data: dict,
                            context: SharedContext) -> dict:
        """Execute a tool with failure handling and logging."""
        if tool_name not in self.tools:
            return {"status": "error", "error_message": f"Unknown tool: {tool_name}"}

        tool = self.tools[tool_name]

        # Execute with retry
        results = await tool.execute_with_retry(input_data)
        last_result = results[-1] if results else None

        if last_result:
            # Log to shared context
            context.tool_call_log.append(ToolCallRecord(
                tool_name=tool_name,
                input_data=input_data,
                output_data=last_result.output if last_result.status == "success" else None,
                latency_ms=last_result.latency_ms,
                status=last_result.status,
                retry_number=last_result.retry_number,
                agent_accepted=last_result.status == "success",
                error_message=last_result.error_message,
            ))

            self._log("tool_call", {
                "tool": tool_name,
                "status": last_result.status,
                "retries": last_result.retry_number,
                "latency_ms": last_result.latency_ms,
            })

            return {
                "status": last_result.status,
                "output": last_result.output,
                "error_message": last_result.error_message,
            }

        return {"status": "error", "error_message": "No results from tool"}

    async def _handle_budget_overflow(self, agent_id: str, context: SharedContext):
        """Handle budget overflow by invoking the compression agent."""
        self._log("compression_triggered", {"agent_id": agent_id})

        compression_agent = self.agents["compression"]
        await compression_agent.execute(context)

        # Reset the overflowing agent's budget
        self.budget_manager.reset_agent(agent_id)

    async def process_query(self, query: str) -> AsyncGenerator[dict, None]:
        """Process a query through the full multi-agent pipeline.

        Yields SSE-compatible events as the pipeline progresses.

        Args:
            query: The user's query string.

        Yields:
            Dict events: {event_type, agent_id, data}
        """
        context = SharedContext(original_query=query)
        start_time = time.time()

        # ─── Step 1: Determine routing ───
        self._log("routing_start", {"query": query[:100]})
        routing = await self._determine_routing(query)
        context.routing_plan = routing.get("routing_plan", {})
        context.routing_justification = routing.get("routing_plan", {}).get("justification", "")

        yield {
            "event_type": "routing_decision",
            "agent_id": "orchestrator",
            "data": {
                "plan": context.routing_plan,
                "justification": context.routing_justification,
            },
        }

        # ─── Step 2: Execute agents in planned order ───
        steps = context.routing_plan.get("steps", [])

        for step in steps:
            agent_name = step.get("agent", "")
            reason = step.get("reason", "")

            if agent_name not in self.agents:
                self._log("agent_skip", {"agent": agent_name, "reason": "Unknown agent"})
                continue

            agent = self.agents[agent_name]

            # Emit agent start event
            yield {
                "event_type": "agent_start",
                "agent_id": agent_name,
                "data": {"reason": reason},
            }

            # Execute the agent
            result = await agent.execute(context)

            # Check for budget overflow → trigger compression
            if result.metadata.get("needs_compression"):
                await self._handle_budget_overflow(agent_name, context)

            # Emit budget update
            budget_status = self.budget_manager.get_status(agent_name)
            yield {
                "event_type": "budget_update",
                "agent_id": agent_name,
                "data": {
                    "consumed": budget_status.consumed,
                    "remaining": budget_status.remaining,
                    "max_budget": budget_status.max_budget,
                },
            }

            # Emit agent complete with streamed tokens
            yield {
                "event_type": "agent_token",
                "agent_id": agent_name,
                "data": {"token": result.output},
            }

            yield {
                "event_type": "agent_complete",
                "agent_id": agent_name,
                "data": {
                    "output": result.output[:500],
                    "latency_ms": result.latency_ms,
                    "token_count": result.token_count,
                },
            }

        # ─── Step 3: Run self-reflection tool ───
        if context.agent_outputs:
            yield {
                "event_type": "tool_call_start",
                "agent_id": "orchestrator",
                "data": {"tool_name": "self_reflection"},
            }

            reflection_result = await self._execute_tool(
                "self_reflection",
                {"agent_outputs": context.agent_outputs},
                context,
            )

            yield {
                "event_type": "tool_call_complete",
                "agent_id": "orchestrator",
                "data": {"tool_name": "self_reflection", "result": reflection_result},
            }

        # ─── Step 4: Finalize ───
        total_latency = (time.time() - start_time) * 1000
        violations = self.budget_manager.get_violations()

        yield {
            "event_type": "done",
            "agent_id": "orchestrator",
            "data": {
                "final_output": context.synthesis_result or context.retrieval_answer or "No output produced",
                "provenance_map": [p.model_dump() for p in context.provenance_map],
                "total_latency_ms": round(total_latency, 2),
                "policy_violations": violations,
                "tool_calls": len(context.tool_call_log),
            },
        }

    def get_all_events(self) -> list[dict]:
        """Return all orchestrator + agent events."""
        all_events = list(self.event_log)
        for agent in self.agents.values():
            all_events.extend(agent.get_events())
        all_events.sort(key=lambda e: e.get("timestamp", 0))
        return all_events
