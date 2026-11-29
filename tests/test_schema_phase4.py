import json
from pathlib import Path

import pytest

from src.agent import (
    GroundedAgent,
    ProviderResponse,
)
from src.corpus import load_corpus
from src.retrieval import HybridRetriever
from src.schemas import FinalResponse
from src.tools import ToolExecutor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


@pytest.fixture
def retrieval_results():
    chunks = load_corpus(DATA_DIR)
    retriever = HybridRetriever(chunks, relevance_threshold=0.12)
    return retriever.retrieve(
        "stage 3a chronic kidney disease albuminuria",
        top_k=3,
    )


def valid_payload(answer="The CKD stage is stage 3a.", chunk_id=None):
    citations = []
    if chunk_id is not None:
        citations = [
            {
                "chunk_id": chunk_id,
                "source_file": "ckd_lab_note.txt",
                "quote": "stage 3a chronic kidney disease",
            }
        ]
    return {
        "answer": answer,
        "status": "supported",
        "confidence": "high",
        "citations": citations,
        "tool_calls_made": [],
        "missing_information": [],
        "refusal_reason": None,
        "requires_human_review": False,
        "metrics": {
            "latency_ms": 10,
            "prompt_tokens": 20,
            "completion_tokens": 10,
            "estimated_cost_usd": 0.0001,
            "repair_attempts": 0,
        },
    }


def test_schema_automatically_requires_human_review():
    payload = valid_payload()
    payload["confidence"] = "low"
    payload["requires_human_review"] = False

    response = FinalResponse.model_validate(payload)
    assert response.requires_human_review is True


@pytest.mark.parametrize(
    "raw_text",
    [
        "{partial",
        '{"answer":"partial"}',
        json.dumps(
            dict(
                valid_payload(),
                unexpected_field="not allowed",
            )
        ),
    ],
)
def test_malformed_unexpected_and_partial_payloads_are_rejected(
    raw_text,
    retrieval_results,
):
    class ExhaustedProvider:
        def generate(self, *, prompt, tools):
            return ProviderResponse(text="{partial")

    agent = GroundedAgent(
        provider=ExhaustedProvider(),
        tool_executor=ToolExecutor(),
    )
    response, attempts, error = agent.validate_structured_response(
        raw_text,
        retrieval_results=retrieval_results,
        tool_calls=[],
        prompt_context="test prompt",
    )

    assert response.status == "error"
    assert response.confidence == "low"
    assert response.requires_human_review is True
    assert attempts == 2
    assert error


def test_hallucinated_chunk_id_is_stripped_and_downgraded(retrieval_results):
    payload = valid_payload(
        answer="Unsupported claim [DOC-999:chunk-001]",
        chunk_id="DOC-999:chunk-001",
    )
    response = FinalResponse.model_validate(payload)

    from src.agent import verify_citation_provenance

    checked, hallucinated = verify_citation_provenance(
        response,
        retrieval_results,
    )
    assert hallucinated == ["DOC-999:chunk-001"]
    assert checked.citations == []
    assert "[DOC-999:chunk-001]" not in checked.answer
    assert checked.confidence == "low"
    assert checked.requires_human_review is True


def test_successful_repair_passes_validation(retrieval_results):
    valid_chunk_id = retrieval_results[0].chunk.chunk_id

    class RepairProvider:
        def __init__(self):
            self.calls = 0

        def generate(self, *, prompt, tools):
            self.calls += 1
            return ProviderResponse(
                text=json.dumps(valid_payload(chunk_id=valid_chunk_id))
            )

    provider = RepairProvider()
    agent = GroundedAgent(
        provider=provider,
        tool_executor=ToolExecutor(),
    )
    response, attempts, error = agent.validate_structured_response(
        '{"answer":"missing fields"}',
        retrieval_results=retrieval_results,
        tool_calls=[],
        prompt_context="test prompt",
    )

    assert provider.calls == 1
    assert attempts == 1
    assert error is None
    assert response.status == "supported"
    assert response.metrics.repair_attempts == 1


def test_exhausted_repair_returns_schema_valid_error(retrieval_results):
    class ExhaustedProvider:
        def generate(self, *, prompt, tools):
            return ProviderResponse(text="{bad")

    agent = GroundedAgent(
        provider=ExhaustedProvider(),
        tool_executor=ToolExecutor(),
    )
    response, attempts, error = agent.validate_structured_response(
        "{bad",
        retrieval_results=retrieval_results,
        tool_calls=[{"name": "lookup_icd10_hcc"}],
        prompt_context="test prompt",
    )

    assert attempts == 2
    assert error
    assert response.status == "error"
    assert response.confidence == "low"
    assert response.requires_human_review is True
    assert response.metrics.repair_attempts == 2
    assert response.tool_calls_made == ["lookup_icd10_hcc"]
    FinalResponse.model_validate(response.model_dump())
