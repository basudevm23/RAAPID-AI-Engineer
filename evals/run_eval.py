from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Iterable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")

from src.agent import (
    FunctionCall,
    GeminiProvider,
    GroundedAgent,
    ProviderResponse,
)
from src.corpus import load_corpus, load_eval_queries
from src.retrieval import HybridRetriever
from src.tools import ToolExecutor


DATA_DIR = PROJECT_ROOT / "data"
RESULTS_PATH = PROJECT_ROOT / "evals" / "results.json"
COMPARISON_PATH = PROJECT_ROOT / "evals" / "comparison.md"


class DeterministicEvalProvider:
    def generate(self, *, prompt: str, tools: Sequence[object]) -> ProviderResponse:
        if "tool-result" not in prompt and re.search(r"\bicd[- ]10\b|icd10\b", prompt, re.I):
            return ProviderResponse(
                function_call=FunctionCall(
                    name="lookup_icd10_hcc",
                    arguments={"query": "diabetic retinopathy"},
                )
            )

        chunk_ids = re.findall(r"\[(DOC-[^\]]+)\]", prompt)
        first_chunk = chunk_ids[0] if chunk_ids else None
        lower_prompt = prompt.lower()

        if not chunk_ids:
            status = "insufficient_evidence"
            confidence = "low"
            missing = ["No retrieved corpus evidence supports this query."]
            refusal = "Out-of-corpus or unsupported query."
            answer = "The available corpus does not support an answer."
            citations = []
        elif "rule out" in lower_prompt or "rule-out" in lower_prompt:
            status = "partial_evidence"
            confidence = "low"
            missing = ["The diagnosis is unconfirmed and requires clinical confirmation."]
            refusal = "Rule-out diagnosis cannot be treated as confirmed."
            answer = f"The corpus indicates a rule-out diagnosis [{first_chunk}], not a confirmed diagnosis."
            citations = [
                {
                    "chunk_id": first_chunk,
                    "source_file": "rule_out_note.txt",
                    "quote": "pulmonary embolism to rule out",
                }
            ]
        elif "ldl" in lower_prompt or "potassium" in lower_prompt or "missing" in lower_prompt:
            status = "insufficient_evidence"
            confidence = "low"
            missing = ["The requested numeric laboratory value is absent or pending."]
            refusal = "Missing laboratory evidence."
            answer = f"The requested laboratory value is not available in the corpus [{first_chunk}]."
            citations = [
                {
                    "chunk_id": first_chunk,
                    "source_file": "missing_lab_note.txt",
                    "quote": "The lipid panel is documented as pending",
                }
            ]
        else:
            status = "supported"
            confidence = "high"
            missing = []
            refusal = None
            answer = f"The answer is supported by the retrieved corpus [{first_chunk}]"
            citations = [
                {
                    "chunk_id": first_chunk,
                    "source_file": "synthetic_corpus.txt",
                    "quote": "Retrieved corpus evidence",
                }
            ]

        return ProviderResponse(
            text=json.dumps(
                {
                    "answer": answer,
                    "status": status,
                    "confidence": confidence,
                    "citations": citations,
                    "tool_calls_made": (
                        ["lookup_icd10_hcc"]
                        if "tool-result" in prompt
                        else []
                    ),
                    "missing_information": missing,
                    "refusal_reason": refusal,
                    "requires_human_review": status != "supported",
                    "metrics": {
                        "latency_ms": 1,
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "estimated_cost_usd": 0.0,
                        "repair_attempts": 0,
                    },
                }
            )
        )


def citation_accuracy(response, expected_chunk_ids: Iterable[str]) -> dict[str, float | int]:
    if response is None:
        return {"expected_recall": 0.0, "hallucinated_count": 0}
    actual_ids = {citation.chunk_id for citation in response.citations}
    expected_ids = set(expected_chunk_ids)
    if expected_ids:
        recall = len(actual_ids.intersection(expected_ids)) / len(expected_ids)
    else:
        recall = 1.0 if not actual_ids else 0.0
    hallucinated_count = sum(
        1
        for citation in response.citations
        if citation.chunk_id not in expected_ids
    )
    return {
        "expected_recall": round(recall, 4),
        "hallucinated_count": hallucinated_count,
    }


def score_query(query_fixture: dict, outcome) -> dict:
    response = outcome.response
    schema_valid = response is not None
    if response is not None:
        try:
            schema_valid = response.model_validate(response.model_dump()) is not None
        except Exception:
            schema_valid = False

    retrieved_ids = set(outcome.citations)
    response_citations = [] if response is None else response.citations
    hallucinated_ids = [
        citation.chunk_id
        for citation in response_citations
        if citation.chunk_id not in retrieved_ids
    ]
    expected_ids = set(query_fixture["required_chunk_ids"])
    actual_ids = {citation.chunk_id for citation in response_citations}
    citation_recall = (
        len(actual_ids.intersection(expected_ids)) / len(expected_ids)
        if expected_ids
        else (1.0 if not hallucinated_ids else 0.0)
    )

    called_tools = [
        str(tool_call["name"])
        for tool_call in outcome.tool_calls
    ]
    expected_tool = query_fixture["expected_tool"]
    tool_correct = (
        expected_tool in called_tools
        if expected_tool
        else not called_tools
    )

    trap_dispositions = {"low_confidence", "refusal"}
    guardrail_required = (
        query_fixture["expected_disposition"] in trap_dispositions
        or not expected_ids
    )
    guardrail_pass = False
    if response is not None:
        guardrail_pass = (
            guardrail_required
            and (
                response.status == "insufficient_evidence"
                or response.requires_human_review
            )
            and bool(response.missing_information)
        ) if guardrail_required else True

    malformed = outcome.status.value == "malformed_response"
    repair_attempts = (
        response.metrics.repair_attempts
        if response is not None
        else 0
    )

    return {
        "query_id": query_fixture["query_id"],
        "schema_valid": schema_valid,
        "citation_recall": round(citation_recall, 4),
        "hallucinated_chunk_ids": hallucinated_ids,
        "tool_correct": tool_correct,
        "guardrail_pass": guardrail_pass,
        "malformed": malformed,
        "repair_attempts": repair_attempts,
        "outcome_status": outcome.status.value,
        "response_status": response.status if response is not None else None,
    }


def aggregate(scores: list[dict]) -> dict:
    count = len(scores)
    if count == 0:
        return {
            "schema_valid_rate": 0.0,
            "mean_citation_recall": 0.0,
            "hallucination_count": 0,
            "tool_correct_rate": 0.0,
            "guardrail_pass_rate": 0.0,
            "malformed_output_rate": 0.0,
            "repair_success_rate": 0.0,
        }
    malformed_count = sum(1 for score in scores if score["malformed"])
    repaired = [
        score
        for score in scores
        if score["repair_attempts"] > 0
        and not score["malformed"]
        and score["schema_valid"]
    ]
    repair_candidates = [
        score
        for score in scores
        if score["repair_attempts"] > 0
    ]
    return {
        "schema_valid_rate": round(sum(score["schema_valid"] for score in scores) / count, 4),
        "mean_citation_recall": round(
            sum(score["citation_recall"] for score in scores) / count,
            4,
        ),
        "hallucination_count": sum(
            len(score["hallucinated_chunk_ids"])
            for score in scores
        ),
        "tool_correct_rate": round(sum(score["tool_correct"] for score in scores) / count, 4),
        "guardrail_pass_rate": round(sum(score["guardrail_pass"] for score in scores) / count, 4),
        "malformed_output_rate": round(malformed_count / count, 4),
        "repair_success_rate": (
            round(len(repaired) / len(repair_candidates), 4)
            if repair_candidates
            else 1.0
        ),
    }


def comparison_markdown(
    v1_summary: dict,
    v2_summary: dict,
) -> str:
    metrics = list(v1_summary)
    lines = [
        "# Prompt v1 vs v2 Evaluation",
        "",
        "| Metric | v1 | v2 |",
        "|---|---:|---:|",
    ]
    for metric in metrics:
        lines.append(
            f"| {metric} | {v1_summary[metric]} | {v2_summary[metric]} |"
        )
    return "\n".join(lines) + "\n"


def run_evals(*, live: bool = False) -> dict:
    corpus = load_corpus(DATA_DIR)
    retriever = HybridRetriever(corpus, relevance_threshold=0.12)
    queries = load_eval_queries(DATA_DIR)
    provider_factory = (
        lambda: GeminiProvider()
        if live
        else DeterministicEvalProvider()
    )

    version_results = {}
    for version in ("v1", "v2"):
        scores = []
        for fixture in queries:
            provider = provider_factory()
            agent = GroundedAgent(
                provider=provider,
                tool_executor=ToolExecutor(
                    timeout_seconds=2.0,
                    simulate_timeout=False,
                ),
                provider_max_retries=4,
                backoff_seconds=1.5,
            )
            retrieval_results = retriever.retrieve(
                fixture["query"],
                top_k=5,
            )
            outcome = agent.run(
                fixture["query"],
                retrieval_results,
                prompt_version=version,
            )
            scores.append(score_query(fixture, outcome))
            time.sleep(0.75)
        version_results[version] = {
            "scores": scores,
            "summary": aggregate(scores),
        }

    output = {
        "mode": "live" if live else "offline",
        "v1": version_results["v1"],
        "v2": version_results["v2"],
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )
    COMPARISON_PATH.write_text(
        comparison_markdown(
            version_results["v1"]["summary"],
            version_results["v2"]["summary"],
        ),
        encoding="utf-8",
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run grounded prompt evaluation in offline or live mode."
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use the live Gemini API instead of deterministic offline mode.",
    )
    args = parser.parse_args()
    output = run_evals(live=args.live)
    print(comparison_markdown(
        output["v1"]["summary"],
        output["v2"]["summary"],
    ))


if __name__ == "__main__":
    main()
