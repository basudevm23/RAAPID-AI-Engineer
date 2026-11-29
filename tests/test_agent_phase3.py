from pathlib import Path

import pytest

from src.agent import (
    AgentOutcomeStatus,
    FunctionCall,
    GroundedAgent,
    MockProvider,
    ProviderRateLimitError,
)
from src.corpus import load_corpus
from src.retrieval import HybridRetriever
from src.tools import (
    EligibilityInput,
    ICD10LookupInput,
    ToolExecutor,
    ToolStatus,
    check_payer_eligibility,
    lookup_icd10_hcc,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


@pytest.fixture
def corpus():
    return load_corpus(DATA_DIR)


@pytest.fixture
def retriever(corpus):
    return HybridRetriever(corpus, relevance_threshold=0.12)


def test_mock_icd10_tool_has_typed_deterministic_output():
    output = lookup_icd10_hcc(
        ICD10LookupInput(query="diabetic retinopathy")
    )

    assert output.status == ToolStatus.SUCCESS
    assert output.code == "E11.319"
    assert "diabetic retinopathy" in output.description.lower()

    repeat_output = lookup_icd10_hcc(
        ICD10LookupInput(query="diabetic retinopathy")
    )
    assert repeat_output == output


def test_mock_eligibility_tool_has_typed_output():
    output = check_payer_eligibility(
        EligibilityInput(member_id="MEMBER-001", service_code="99397")
    )
    assert output.status == ToolStatus.SUCCESS
    assert output.eligible is True


def test_tool_timeout_hook_returns_fallback(retriever):
    provider = MockProvider(
        function_call=FunctionCall(
            name="lookup_icd10_hcc",
            arguments={"query": "diabetic retinopathy"},
        )
    )
    agent = GroundedAgent(
        provider=provider,
        tool_executor=ToolExecutor(simulate_timeout=True),
    )
    results = retriever.retrieve("diabetes diabetic retinopathy", top_k=3)

    outcome = agent.run("What diabetes code applies?", results)
    assert outcome.status == AgentOutcomeStatus.TOOL_TIMEOUT
    assert outcome.turns == 1
    assert outcome.tool_calls == ()
    assert outcome.detail


def test_agent_invokes_tool_and_returns_answer(retriever):
    provider = MockProvider(
        function_call=FunctionCall(
            name="lookup_icd10_hcc",
            arguments={"query": "diabetic retinopathy"},
        )
    )
    agent = GroundedAgent(
        provider=provider,
        tool_executor=ToolExecutor(timeout_seconds=1.0),
    )
    results = retriever.retrieve("diabetes diabetic retinopathy", top_k=3)

    outcome = agent.run("What diabetes code applies?", results)
    assert outcome.status == AgentOutcomeStatus.ANSWER
    assert outcome.tool_calls
    assert outcome.tool_calls[0]["name"] == "lookup_icd10_hcc"
    assert outcome.turns == 2
    assert outcome.citations


def test_no_tool_needed_query_returns_answer(retriever):
    provider = MockProvider(text="The CKD stage is stage 3a.")
    agent = GroundedAgent(
        provider=provider,
        tool_executor=ToolExecutor(),
    )
    results = retriever.retrieve("stage 3a chronic kidney disease", top_k=3)

    outcome = agent.run("What CKD stage is documented?", results)
    assert outcome.status == AgentOutcomeStatus.ANSWER
    assert outcome.tool_calls == ()
    assert outcome.turns == 1


def test_empty_retrieval_short_circuits_before_provider(retriever):
    class FailIfCalledProvider:
        def generate(self, *, prompt, tools):
            raise AssertionError("Provider must not be called")

    agent = GroundedAgent(
        provider=FailIfCalledProvider(),
        tool_executor=ToolExecutor(),
    )

    outcome = agent.run(
        "exoplanet atmosphere",
        retriever.retrieve("exoplanet atmosphere", top_k=5),
    )
    assert outcome.status == AgentOutcomeStatus.EMPTY_RETRIEVAL
    assert outcome.turns == 0
    assert outcome.text is None


def test_max_tool_turn_cap_stops_repeated_calls(retriever):
    call = FunctionCall(
        name="lookup_icd10_hcc",
        arguments={"query": "diabetes"},
    )
    provider = MockProvider(function_call=call, repeated_tool_calls=True)
    agent = GroundedAgent(
        provider=provider,
        tool_executor=ToolExecutor(),
        max_tool_turns=3,
    )
    results = retriever.retrieve("diabetes retinopathy", top_k=3)

    outcome = agent.run("Repeat the ICD lookup.", results)
    assert outcome.status == AgentOutcomeStatus.MAX_TURNS
    assert outcome.turns == 3
    assert len(outcome.tool_calls) == 3


def test_malformed_provider_response_is_structured(retriever):
    provider = MockProvider(malformed=True)
    agent = GroundedAgent(
        provider=provider,
        tool_executor=ToolExecutor(),
    )
    results = retriever.retrieve("diabetes retinopathy", top_k=3)

    outcome = agent.run("Malformed response case.", results)
    assert outcome.status == AgentOutcomeStatus.MALFORMED_RESPONSE
    assert outcome.detail


def test_rate_limit_retries_then_returns_structured_outcome(retriever):
    provider = MockProvider(
        provider_error=ProviderRateLimitError("429 rate limit"),
    )
    agent = GroundedAgent(
        provider=provider,
        tool_executor=ToolExecutor(),
        provider_max_retries=2,
        backoff_seconds=0,
    )
    results = retriever.retrieve("diabetes retinopathy", top_k=3)

    outcome = agent.run("Rate limit case.", results)
    assert outcome.status == AgentOutcomeStatus.RATE_LIMIT
    assert "429" in outcome.detail
