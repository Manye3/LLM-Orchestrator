"""Tests for the evaluation pipeline."""

import pytest
from src.evaluation.test_cases import get_test_cases, ALL_TEST_CASES
from src.evaluation.scorer import score_test_case, score_correctness
from src.evaluation.harness import run_evaluation
from src.evaluation.diff_reporter import diff_eval_runs, format_diff_table
from src.schemas.context import SharedContext


class TestTestCases:
    def test_total_cases(self):
        assert len(ALL_TEST_CASES) == 15

    def test_baseline_cases(self):
        cases = get_test_cases("baseline")
        assert len(cases) == 5

    def test_ambiguous_cases(self):
        cases = get_test_cases("ambiguous")
        assert len(cases) == 5

    def test_adversarial_cases(self):
        cases = get_test_cases("adversarial")
        assert len(cases) == 5

    def test_case_ids_unique(self):
        ids = [tc.id for tc in ALL_TEST_CASES]
        assert len(ids) == len(set(ids))


class TestScorer:
    def test_correctness_exact_match(self):
        context = SharedContext(original_query="test")
        context.synthesis_result = "The capital of France is Paris"
        tc = get_test_cases("baseline")[0]  # B1: capital of France
        score = score_correctness(context, tc)
        assert score.score > 0.5

    def test_all_dimensions(self):
        context = SharedContext(original_query="test")
        context.synthesis_result = "Some answer"
        tc = get_test_cases("baseline")[0]
        scores = score_test_case(context, tc)
        assert len(scores) == 6
        dims = [s.dimension for s in scores]
        assert "correctness" in dims
        assert "citation_accuracy" in dims
        assert "budget_compliance" in dims

    def test_each_score_has_justification(self):
        context = SharedContext(original_query="test")
        tc = get_test_cases("baseline")[0]
        scores = score_test_case(context, tc)
        for score in scores:
            assert score.justification, f"Missing justification for {score.dimension}"


class TestEvalHarness:
    @pytest.mark.asyncio
    async def test_run_single_case(self):
        result = await run_evaluation(test_case_ids=["B1"])
        assert result.total_cases == 1
        assert len(result.results) == 1

    @pytest.mark.asyncio
    async def test_run_summary(self):
        result = await run_evaluation(test_case_ids=["B1", "A1"])
        summary = result.summary
        assert "baseline" in summary or "ambiguous" in summary

    @pytest.mark.asyncio
    async def test_db_records(self):
        result = await run_evaluation(test_case_ids=["B1"])
        records = result.to_db_records()
        assert len(records) == 6  # 6 dimensions for 1 case


class TestDiffReporter:
    @pytest.mark.asyncio
    async def test_diff_two_runs(self):
        run1 = await run_evaluation(test_case_ids=["B1"])
        run2 = await run_evaluation(test_case_ids=["B1"])
        diff = diff_eval_runs(run1, run2)
        assert "deltas" in diff
        assert diff["regressions"] >= 0

    @pytest.mark.asyncio
    async def test_format_diff(self):
        run1 = await run_evaluation(test_case_ids=["B1"])
        run2 = await run_evaluation(test_case_ids=["B1"])
        diff = diff_eval_runs(run1, run2)
        table = format_diff_table(diff)
        assert "B1" in table
