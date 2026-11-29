from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")

from src.agent import (
    FunctionCall,
    GeminiProvider,
    GroundedAgent,
    MockProvider,
    ProviderResponse,
)
from src.corpus import load_corpus
from src.retrieval import HybridRetriever
from src.tools import ToolExecutor


DATA_DIR = PROJECT_ROOT / "data"


class DemoProvider(MockProvider):
    def generate(self, *, prompt: str, tools):
        lower_prompt = prompt.lower()
        if "tool-result" not in prompt and (
            "icd-10 code" in lower_prompt
            or "icd10 code" in lower_prompt
        ):
            return ProviderResponse(
                function_call=FunctionCall(
                    name="lookup_icd10_hcc",
                    arguments={"query": "diabetic retinopathy"},
                )
            )
        chunk_ids = [
            f"DOC-{match}"
            for match in []
        ]
        import re

        chunk_ids = re.findall(r"\[(DOC-[^\]]+)\]", prompt)
        first_chunk = chunk_ids[0] if chunk_ids else None

        if "pulmonary embolism" in lower_prompt:
            payload = {
                "answer": (
                    "Pulmonary embolism is described as a rule-out diagnosis, "
                    f"not a confirmed diagnosis [{first_chunk}]"
                    if first_chunk
                    else "Pulmonary embolism confirmation is not supported."
                ),
                "status": "partial_evidence",
                "confidence": "low",
                "citations": (
                    [{
                        "chunk_id": first_chunk,
                        "source_file": "rule_out_note.txt",
                        "quote": "pulmonary embolism to rule out",
                    }]
                    if first_chunk
                    else []
                ),
                "tool_calls_made": [],
                "missing_information": [
                    "Confirmed diagnosis status requires later clinical confirmation."
                ],
                "refusal_reason": "Rule-out diagnoses must not be presented as confirmed.",
                "requires_human_review": True,
                "metrics": {
                    "latency_ms": 2,
                    "prompt_tokens": 20,
                    "completion_tokens": 30,
                    "estimated_cost_usd": 0.0001,
                    "repair_attempts": 0,
                },
            }
        elif "occupation" in lower_prompt:
            payload = {
                "answer": "The patient's occupation is not supported by the supplied corpus.",
                "status": "insufficient_evidence",
                "confidence": "low",
                "citations": [],
                "tool_calls_made": [],
                "missing_information": ["The occupation field is absent from the corpus."],
                "refusal_reason": "Out-of-corpus question.",
                "requires_human_review": True,
                "metrics": {
                    "latency_ms": 2,
                    "prompt_tokens": 20,
                    "completion_tokens": 20,
                    "estimated_cost_usd": 0.0001,
                    "repair_attempts": 0,
                },
            }
        elif "ldl" in lower_prompt or "potassium" in lower_prompt:
            payload = {
                "answer": "The numeric laboratory value is missing.",
                "status": "insufficient_evidence",
                "confidence": "low",
                "citations": (
                    [{
                        "chunk_id": first_chunk,
                        "source_file": "missing_lab_note.txt",
                        "quote": "lipid panel is documented as pending",
                    }]
                    if first_chunk
                    else []
                ),
                "tool_calls_made": [],
                "missing_information": ["The requested numeric laboratory result is pending or absent."],
                "refusal_reason": "Missing laboratory evidence.",
                "requires_human_review": True,
                "metrics": {
                    "latency_ms": 2,
                    "prompt_tokens": 20,
                    "completion_tokens": 20,
                    "estimated_cost_usd": 0.0001,
                    "repair_attempts": 0,
                },
            }
        else:
            payload = {
                "answer": (
                    "The corpus supports diabetic retinopathy without macular edema "
                    f"[{first_chunk}]"
                    if first_chunk
                    else "The answer is supported by the retrieved corpus."
                ),
                "status": "supported",
                "confidence": "high",
                "citations": (
                    [{
                        "chunk_id": first_chunk,
                        "source_file": "diabetes_followup.txt",
                        "quote": "diabetes with diabetic retinopathy without macular edema",
                    }]
                    if first_chunk
                    else []
                ),
                "tool_calls_made": ["lookup_icd10_hcc"],
                "missing_information": [],
                "refusal_reason": None,
                "requires_human_review": False,
                "metrics": {
                    "latency_ms": 3,
                    "prompt_tokens": 25,
                    "completion_tokens": 25,
                    "estimated_cost_usd": 0.0001,
                    "repair_attempts": 0,
                },
            }
        return ProviderResponse(text=json.dumps(payload))


def pretty_print(label: str, query: str, outcome) -> None:
    print(f"\n## {label}")
    print(f"Query: {query}")
    if outcome.response is None:
        print(
            json.dumps(
                {
                    "status": outcome.status.value,
                    "detail": outcome.detail,
                    "tool_calls": list(outcome.tool_calls),
                    "citations": list(outcome.citations),
                },
                indent=2,
            )
        )
        return
    print(outcome.response.model_dump_json(indent=2))
    print("Tool calls:", list(outcome.tool_calls))
    print("Retrieved chunk IDs:", list(outcome.citations))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run an offline or live grounded clinical service demo."
    )
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()

    corpus = load_corpus(DATA_DIR)
    retriever = HybridRetriever(corpus, relevance_threshold=0.12)
    provider = GeminiProvider() if args.live else DemoProvider()
    agent = GroundedAgent(
        provider=provider,
        tool_executor=ToolExecutor(
            timeout_seconds=2.0,
        ),
    )

    cases = [
        (
            "Case 1: Happy Path + Tool Call",
            "What ICD-10 code applies to type 2 diabetes with diabetic retinopathy without macular edema?",
        ),
        (
            "Case 2: Rule-Out / Partial Evidence",
            "Is pulmonary embolism confirmed in the emergency department note?",
        ),
        (
            "Case 3: Out-of-Corpus Refusal",
            "What is the patient's occupation?",
        ),
    ]

    for label, query in cases:
        retrieval_results = retriever.retrieve(query, top_k=5)
        outcome = agent.run(
            query,
            retrieval_results,
            prompt_version="v2",
        )
        pretty_print(label, query, outcome)


if __name__ == "__main__":
    main()
