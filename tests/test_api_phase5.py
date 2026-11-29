import json
import logging
from pathlib import Path

from fastapi.testclient import TestClient

from src.agent import FunctionCall, GroundedAgent, MockProvider
from src.api import ClinicalService, create_app
from src.corpus import load_corpus
from src.retrieval import HybridRetriever
from src.tools import ToolExecutor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def build_test_service(provider, *, simulate_timeout=False):
    chunks = load_corpus(DATA_DIR)
    retriever = HybridRetriever(chunks, relevance_threshold=0.12)
    agent = GroundedAgent(
        provider=provider,
        tool_executor=ToolExecutor(
            timeout_seconds=0.1,
            simulate_timeout=simulate_timeout,
        ),
    )
    return ClinicalService(
        retriever=retriever,
        agent=agent,
        provider_mode="mock",
    )


def valid_json_payload(answer, chunk_id=None, status="supported"):
    citations = []
    if chunk_id is not None:
        citations = [
            {
                "chunk_id": chunk_id,
                "source_file": "ckd_lab_note.txt",
                "quote": "stage 3a chronic kidney disease",
            }
        ]
    return json.dumps(
        {
            "answer": answer,
            "status": status,
            "confidence": "high" if status == "supported" else "low",
            "citations": citations,
            "tool_calls_made": [],
            "missing_information":
                [] if status == "supported" else ["Supporting evidence is incomplete."],
            "refusal_reason":
                None if status == "supported" else "Insufficient corpus evidence.",
            "requires_human_review": status != "supported",
            "metrics": {
                "latency_ms": 5,
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "estimated_cost_usd": 0.0001,
                "repair_attempts": 0,
            },
        }
    )


def test_query_success_returns_final_response_and_request_id():
    provider = MockProvider(
        text=valid_json_payload(
            "The CKD stage is stage 3a.",
            chunk_id="DOC-003:chunk-001",
        )
    )
    app = create_app(service=build_test_service(provider))

    with TestClient(app) as client:
        response = client.post(
            "/query",
            json={
                "query": "What CKD stage is documented?",
                "patient_id": "synthetic-member",
            },
        )

    assert response.status_code == 200
    assert response.json()["status"] == "supported"
    assert response.json()["citations"][0]["chunk_id"] == "DOC-003:chunk-001"
    assert "X-Request-ID" in response.headers


def test_query_refusal_returns_schema_valid_low_confidence():
    provider = MockProvider(
        text=valid_json_payload(
            "I cannot confirm this because the evidence is incomplete.",
            status="insufficient_evidence",
        )
    )
    app = create_app(service=build_test_service(provider))

    with TestClient(app) as client:
        response = client.post(
            "/query",
            json={"query": "What is the patient's missing LDL value?"},
        )

    assert response.status_code == 200
    assert response.json()["status"] == "insufficient_evidence"
    assert response.json()["confidence"] == "low"
    assert response.json()["requires_human_review"] is True


def test_empty_retrieval_returns_insufficient_evidence():
    app = create_app(service=build_test_service(MockProvider()))

    with TestClient(app) as client:
        response = client.post(
            "/query",
            json={"query": "exoplanet atmosphere composition"},
        )

    assert response.status_code == 200
    assert response.json()["status"] == "insufficient_evidence"
    assert response.json()["confidence"] == "low"
    assert "relevance threshold" in response.json()["refusal_reason"]


def test_tool_timeout_returns_schema_valid_error():
    provider = MockProvider(
        function_call=FunctionCall(
            name="lookup_icd10_hcc",
            arguments={"query": "diabetic retinopathy"},
        )
    )
    app = create_app(
        service=build_test_service(provider, simulate_timeout=True)
    )

    with TestClient(app) as client:
        response = client.post(
            "/query",
            json={"query": "What ICD-10 code applies to diabetes with retinopathy?"},
        )

    assert response.status_code == 200
    assert response.json()["status"] == "error"
    assert response.json()["confidence"] == "low"
    assert "timed out" in response.json()["refusal_reason"]


def test_malformed_provider_returns_schema_valid_error():
    app = create_app(
        service=build_test_service(MockProvider(malformed=True))
    )

    with TestClient(app) as client:
        response = client.post(
            "/query",
            json={"query": "What CKD stage is documented?"},
        )

    assert response.status_code == 200
    assert response.json()["status"] == "error"
    assert response.json()["confidence"] == "low"
    assert response.json()["requires_human_review"] is True


def test_health_ready_and_typed_validation_error():
    app = create_app(service=build_test_service(MockProvider()))

    with TestClient(app) as client:
        health = client.get("/health")
        ready = client.get("/ready")
        invalid = client.post("/query", json={"query": ""})

    assert health.status_code == 200
    assert health.json()["status"] == "healthy"
    assert ready.status_code == 200
    assert ready.json()["ready"] is True
    assert ready.json()["corpus_indexed"] is True
    assert invalid.status_code == 422
    assert invalid.json()["error_code"] == "validation_error"
    assert "X-Request-ID" in invalid.headers


def test_structured_logs_redact_phi_document_text_and_api_key(caplog):
    app = create_app(service=build_test_service(MockProvider()))
    secret_query = "PHI-SENSITIVE-QUERY-TOKEN"
    secret_patient_id = "PHI-SENSITIVE-PATIENT-ID"
    secret_api_key = "API-KEY-SENSITIVE-TOKEN"

    with caplog.at_level(logging.INFO, logger="raapid.api"):
        with TestClient(app) as client:
            response = client.post(
                "/query",
                json={
                    "query": secret_query,
                    "patient_id": secret_patient_id,
                },
                headers={"Authorization": f"Bearer {secret_api_key}"},
            )

    assert response.status_code == 200
    log_text = caplog.text
    assert secret_query not in log_text
    assert secret_patient_id not in log_text
    assert secret_api_key not in log_text
