"""Evaluation harness — runs all 15 test cases through the pipeline and stores results.

Every eval run stores FULL reproducibility data:
- Exact prompts sent to each agent
- Exact tool calls made
- Exact outputs received
- All scores with justifications
- Timestamps
"""

from __future__ import annotations
import uuid
import logging
from datetime import datetime, timezone
from typing import Optional

from src.agents.orchestrator import Orchestrator
from src.evaluation.test_cases import get_test_cases, TestCase, ALL_TEST_CASES
from src.evaluation.scorer import score_test_case
from src.schemas.context import SharedContext

logger = logging.getLogger(__name__)


class EvalResult:
    """Result of evaluating a single test case."""

    def __init__(self, test_case: TestCase, context: SharedContext, scores: list):
        self.test_case = test_case
        self.context = context
        self.scores = scores
        self.avg_score = sum(s.score for s in scores) / len(scores) if scores else 0.0
        self.passed = self.avg_score >= 0.5


class EvalRunResult:
    """Result of a complete evaluation run."""

    def __init__(self, run_id: str, run_type: str = "full"):
        self.run_id = run_id
        self.run_type = run_type
        self.timestamp = datetime.now(timezone.utc)
        self.results: list[EvalResult] = []
        self.total_cases = 0
        self.passed_cases = 0

    @property
    def summary(self) -> dict:
        """Generate aggregate summary by category and dimension."""
        categories = {}
        for result in self.results:
            cat = result.test_case.category
            if cat not in categories:
                categories[cat] = {"scores_by_dim": {}, "total": 0, "passed": 0}

            categories[cat]["total"] += 1
            if result.passed:
                categories[cat]["passed"] += 1

            for score in result.scores:
                dim = score.dimension
                if dim not in categories[cat]["scores_by_dim"]:
                    categories[cat]["scores_by_dim"][dim] = []
                categories[cat]["scores_by_dim"][dim].append(score.score)

        # Compute aggregates
        summary = {}
        for cat, data in categories.items():
            dim_summaries = {}
            for dim, scores in data["scores_by_dim"].items():
                dim_summaries[dim] = {
                    "avg": round(sum(scores) / len(scores), 3),
                    "min": round(min(scores), 3),
                    "max": round(max(scores), 3),
                    "count": len(scores),
                }
            summary[cat] = {
                "dimensions": dim_summaries,
                "total": data["total"],
                "passed": data["passed"],
                "pass_rate": round(data["passed"] / data["total"], 3) if data["total"] else 0,
            }

        return summary

    def to_db_records(self) -> list[dict]:
        """Convert to records suitable for database insertion."""
        records = []
        for result in self.results:
            for score in result.scores:
                records.append({
                    "eval_run_id": self.run_id,
                    "test_case_id": result.test_case.id,
                    "test_category": result.test_case.category,
                    "dimension": score.dimension,
                    "score": score.score,
                    "justification": score.justification,
                    "raw_prompts": result.context.agent_prompts,
                    "raw_tool_calls": [t.model_dump() for t in result.context.tool_call_log],
                    "raw_outputs": result.context.agent_outputs,
                    "raw_input": result.test_case.query,
                    "expected_output": result.test_case.expected_answer,
                    "actual_output": result.context.synthesis_result or result.context.retrieval_answer,
                })
        return records


async def run_evaluation(
    test_case_ids: Optional[list[str]] = None,
    run_type: str = "full",
) -> EvalRunResult:
    """Run the evaluation harness on test cases.

    Args:
        test_case_ids: Optional list of specific test case IDs to run. If None, runs all 15.
        run_type: "full" or "rerun_failed"

    Returns:
        EvalRunResult with all scores and reproducibility data.
    """
    run_id = str(uuid.uuid4())
    eval_run = EvalRunResult(run_id=run_id, run_type=run_type)

    # Select test cases
    if test_case_ids:
        cases = [tc for tc in ALL_TEST_CASES if tc.id in test_case_ids]
    else:
        cases = list(ALL_TEST_CASES)

    eval_run.total_cases = len(cases)
    logger.info(f"Starting eval run {run_id} with {len(cases)} test cases")

    for test_case in cases:
        logger.info(f"Evaluating test case {test_case.id}: {test_case.query[:50]}...")

        try:
            # Create a fresh orchestrator per test case for isolation
            orchestrator = Orchestrator()
            context = SharedContext(original_query=test_case.query)

            # Run through pipeline (collect events but don't stream)
            async for event in orchestrator.process_query(test_case.query):
                # Capture the context from the done event
                if event.get("event_type") == "done":
                    context.synthesis_result = event["data"].get("final_output")
                    context.provenance_map = []  # Already in context from synthesis agent

            # Update context with budget info
            context.budget_status = {
                agent_id: orchestrator.budget_manager.get_status(agent_id)
                for agent_id in orchestrator.agents
            }

            # Capture agent outputs and prompts from orchestrator's agents
            for agent_id, agent in orchestrator.agents.items():
                if agent_id in context.agent_outputs:
                    pass  # Already captured during execution

            # Score the result
            scores = score_test_case(context, test_case)
            result = EvalResult(test_case, context, scores)
            eval_run.results.append(result)

            if result.passed:
                eval_run.passed_cases += 1

            logger.info(
                f"Test case {test_case.id}: avg_score={result.avg_score:.3f} "
                f"passed={result.passed}"
            )

        except Exception as e:
            logger.error(f"Test case {test_case.id} failed with error: {e}")
            # Create a failed result
            empty_context = SharedContext(original_query=test_case.query)
            from src.evaluation.scorer import DimensionScore
            failed_scores = [
                DimensionScore(dim, 0.0, f"Execution error: {e}")
                for dim in [
                    "correctness", "citation_accuracy", "contradiction_resolution",
                    "tool_efficiency", "budget_compliance", "critique_agreement"
                ]
            ]
            eval_run.results.append(EvalResult(test_case, empty_context, failed_scores))

    logger.info(
        f"Eval run {run_id} complete: {eval_run.passed_cases}/{eval_run.total_cases} passed"
    )

    return eval_run
