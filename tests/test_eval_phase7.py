import json
from pathlib import Path

from evals.run_eval import (
    aggregate,
    citation_accuracy,
    comparison_markdown,
    run_evals,
)
from src.agent import AgentOutcome, AgentOutcomeStatus
from src.schemas import Citation, FinalResponse, ResponseMetrics


def make_response(
    *,
    status="supported",
    confidence="high",
    citations=None,
    missing_information=None,
    repair_attempts=0,
):
    return FinalResponse(
        answer="Synthetic grounded answer",
        status=status,
        confidence=confidence,
        citations=citations or [],
        tool_calls_made=[],
        missing_information=missing_information or [],
        refusal_reason=None,
        requires_human_review=(
            confidence != "high"
            or status != "supported"
            or bool(missing_information)
        ),
        metrics=ResponseMetrics(
            latency_ms=5,
            prompt_tokens=10,
            completion_tokens=5,
            estimated_cost_usd=0.0001,
            repair_attempts=repair_attempts,
        ),
    )


def test_citation_accuracy_and_hallucination_count():
    response = make_response(
        citations=[
            Citation(
                chunk_id="DOC-001:chunk-001",
                source_file="diabetes_followup.txt",
                quote="type 2 diabetes",
            ),
            Citation(
                chunk_id="DOC-999:chunk-001",
                source_file="invented.txt",
                quote="invented",
            ),
        ]
    )
    result = citation_accuracy(
        response,
        ["DOC-001:chunk-001", "DOC-002:chunk-001"],
    )

    assert result["expected_recall"] == 0.5
    assert result["hallucinated_count"] == 1


def test_aggregate_summary_rates():
    scores = [
        {
            "schema_valid": True,
            "citation_recall": 1.0,
            "hallucinated_chunk_ids": [],
            "tool_correct": True,
            "guardrail_pass": True,
            "malformed": False,
            "repair_attempts": 0,
        },
        {
            "schema_valid": True,
            "citation_recall": 0.5,
            "hallucinated_chunk_ids": ["DOC-X"],
            "tool_correct": False,
            "guardrail_pass": False,
            "malformed": True,
            "repair_attempts": 2,
        },
    ]
    summary = aggregate(scores)

    assert summary["schema_valid_rate"] == 1.0
    assert summary["mean_citation_recall"] == 0.75
    assert summary["hallucination_count"] == 1
    assert summary["tool_correct_rate"] == 0.5
    assert summary["guardrail_pass_rate"] == 0.5
    assert summary["malformed_output_rate"] == 0.5
    assert summary["repair_success_rate"] == 0.0


def test_comparison_markdown_contains_v1_v2_columns():
    summary = {
        "schema_valid_rate": 1.0,
        "mean_citation_recall": 0.8,
        "hallucination_count": 0,
        "tool_correct_rate": 1.0,
        "guardrail_pass_rate": 0.9,
        "malformed_output_rate": 0.0,
        "repair_success_rate": 1.0,
    }
    markdown = comparison_markdown(summary, summary)

    assert "| Metric | v1 | v2 |" in markdown
    assert "mean_citation_recall" in markdown
    assert "| schema_valid_rate | 1.0 | 1.0 |" in markdown


def test_offline_eval_runs_and_writes_artifacts(tmp_path, monkeypatch):
    project_root = Path(__file__).resolve().parents[1]
    results_path = project_root / "evals" / "results.json"
    comparison_path = project_root / "evals" / "comparison.md"

    output = run_evals(live=False)

    assert output["mode"] == "offline"
    assert set(output) == {"mode", "v1", "v2"}
    assert len(output["v1"]["scores"]) >= 5
    assert len(output["v2"]["scores"]) >= 5
    assert results_path.exists()
    assert comparison_path.exists()

    parsed = json.loads(results_path.read_text(encoding="utf-8"))
    assert "v1" in parsed
    assert "v2" in parsed
