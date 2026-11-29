from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.agent import GroundedAgent
from src.api import ClinicalService, create_app
from src.corpus import load_corpus
from src.prompts import (
    SUPPORTED_PROMPT_VERSIONS,
    UnknownPromptVersionError,
    load_prompt,
)
from src.retrieval import HybridRetriever
from src.tools import ToolExecutor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


class RecordingProvider:
    def __init__(self):
        self.prompts = []

    def generate(self, *, prompt, tools):
        self.prompts.append(prompt)
        from src.agent import MockProvider

        return MockProvider().generate(prompt=prompt, tools=tools)


def build_test_service(provider):
    chunks = load_corpus(DATA_DIR)
    retriever = HybridRetriever(chunks, relevance_threshold=0.12)
    agent = GroundedAgent(
        provider=provider,
        tool_executor=ToolExecutor(),
    )
    return ClinicalService(
        retriever=retriever,
        agent=agent,
        provider_mode="mock",
    )


def test_supported_prompt_versions_load():
    assert SUPPORTED_PROMPT_VERSIONS == ("v1", "v2")

    v1 = load_prompt("v1")
    v2 = load_prompt("v2")

    assert "retrieval-augmented" in v1
    assert "STRICT GROUNDING" in v2.upper()
    assert v1 != v2


def test_v2_contains_required_guardrail_clauses():
    v2 = load_prompt("v2").lower()

    required_clauses = [
        "zero parametric knowledge",
        "rule-out",
        "missing laboratory",
        "valid json",
        "tool result",
        "missing_information",
        "confidence",
        "requires_human_review",
        "never invent",
    ]
    for clause in required_clauses:
        assert clause in v2


def test_v1_is_naive_baseline_and_not_hardened():
    v1 = load_prompt("v1").lower()
    v2 = load_prompt("v2").lower()

    assert "strict" not in v1
    assert "rule-out" not in v1
    assert "tool result" not in v1
    assert "strict grounding" not in v1
    assert "abstain" not in v1
    assert "zero parametric knowledge" in v2


@pytest.mark.parametrize("unknown_version", ["v0", "production", "", "V2"])
def test_unknown_prompt_version_is_rejected(unknown_version):
    with pytest.raises(UnknownPromptVersionError, match="Unknown prompt_version"):
        load_prompt(unknown_version)


def test_agent_switches_between_v1_and_v2_prompts():
    chunks = load_corpus(DATA_DIR)
    retriever = HybridRetriever(chunks, relevance_threshold=0.12)
    results = retriever.retrieve(
        "stage 3a chronic kidney disease",
        top_k=3,
    )

    v1_provider = RecordingProvider()
    v1_agent = GroundedAgent(
        provider=v1_provider,
        tool_executor=ToolExecutor(),
    )
    v1_agent.run(
        "What CKD stage is documented?",
        results,
        prompt_version="v1",
    )

    v2_provider = RecordingProvider()
    v2_agent = GroundedAgent(
        provider=v2_provider,
        tool_executor=ToolExecutor(),
    )
    v2_agent.run(
        "What CKD stage is documented?",
        results,
        prompt_version="v2",
    )

    assert "retrieval-augmented" in v1_provider.prompts[0].lower()
    assert "zero parametric knowledge" in v2_provider.prompts[0].lower()
    assert v1_provider.prompts[0] != v2_provider.prompts[0]


def test_agent_rejects_unknown_prompt_version():
    agent = GroundedAgent(
        provider=RecordingProvider(),
        tool_executor=ToolExecutor(),
    )

    with pytest.raises(UnknownPromptVersionError):
        agent.run("A question", [], prompt_version="v999")


def test_api_accepts_v1_v2_and_rejects_unknown_version():
    provider = RecordingProvider()
    app = create_app(service=build_test_service(provider))

    with TestClient(app) as client:
        v1_response = client.post(
            "/query",
            json={"query": "What CKD stage is documented?", "prompt_version": "v1"},
        )
        v2_response = client.post(
            "/query",
            json={"query": "What CKD stage is documented?", "prompt_version": "v2"},
        )
        invalid_response = client.post(
            "/query",
            json={"query": "What CKD stage is documented?", "prompt_version": "v999"},
        )

    assert v1_response.status_code == 200
    assert v2_response.status_code == 200
    assert invalid_response.status_code == 422
