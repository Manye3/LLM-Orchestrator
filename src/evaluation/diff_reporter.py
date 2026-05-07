"""Diff reporter — compares two eval runs to surface regressions.

Re-running eval on same inputs produces diff-able output so
regressions are immediately visible.
"""

from __future__ import annotations
from dataclasses import dataclass
from src.evaluation.harness import EvalRunResult


@dataclass
class ScoreDelta:
    """Change in score between two eval runs for one test case + dimension."""

    test_case_id: str
    dimension: str
    old_score: float
    new_score: float
    delta: float
    regression: bool
    improvement: bool


def diff_eval_runs(old_run: EvalRunResult, new_run: EvalRunResult) -> dict:
    """Compare two eval runs and produce a diff report.

    Returns:
        {
            "deltas": [ScoreDelta],
            "regressions": int,
            "improvements": int,
            "unchanged": int,
            "summary": str
        }
    """
    # Build lookup from old run
    old_scores = {}
    for result in old_run.results:
        for score in result.scores:
            key = (result.test_case.id, score.dimension)
            old_scores[key] = score.score

    # Compare with new run
    deltas = []
    regressions = 0
    improvements = 0
    unchanged = 0

    for result in new_run.results:
        for score in result.scores:
            key = (result.test_case.id, score.dimension)
            old_score = old_scores.get(key, 0.0)
            delta = round(score.score - old_score, 4)

            is_regression = delta < -0.05  # 5% tolerance
            is_improvement = delta > 0.05

            if is_regression:
                regressions += 1
            elif is_improvement:
                improvements += 1
            else:
                unchanged += 1

            deltas.append(ScoreDelta(
                test_case_id=result.test_case.id,
                dimension=score.dimension,
                old_score=old_score,
                new_score=score.score,
                delta=delta,
                regression=is_regression,
                improvement=is_improvement,
            ))

    summary_parts = []
    if regressions > 0:
        summary_parts.append(f"⚠️ {regressions} regressions detected")
    if improvements > 0:
        summary_parts.append(f"✅ {improvements} improvements")
    summary_parts.append(f"➡️ {unchanged} unchanged")

    return {
        "old_run_id": old_run.run_id,
        "new_run_id": new_run.run_id,
        "deltas": deltas,
        "regressions": regressions,
        "improvements": improvements,
        "unchanged": unchanged,
        "summary": " | ".join(summary_parts),
    }


def format_diff_table(diff_result: dict) -> str:
    """Format diff as a human-readable table."""
    lines = [
        f"Eval Diff: {diff_result['old_run_id'][:8]} → {diff_result['new_run_id'][:8]}",
        f"{diff_result['summary']}",
        "",
        f"{'Test Case':<10} {'Dimension':<25} {'Old':>6} {'New':>6} {'Delta':>8} {'Status':<12}",
        "-" * 75,
    ]

    for delta in sorted(diff_result["deltas"], key=lambda d: d.delta):
        status = "⚠️ REGRESS" if delta.regression else ("✅ IMPROVE" if delta.improvement else "  ─")
        lines.append(
            f"{delta.test_case_id:<10} {delta.dimension:<25} "
            f"{delta.old_score:>6.3f} {delta.new_score:>6.3f} "
            f"{delta.delta:>+8.4f} {status:<12}"
        )

    return "\n".join(lines)
