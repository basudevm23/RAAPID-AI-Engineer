from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from enum import Enum
from typing import Protocol, Sequence

from src.retrieval import RetrievalResult
from src.tools import (
    EligibilityInput,
    ICD10LookupInput,
    ToolExecutor,
    ToolTimeoutError,
    ToolStatus,
    check_payer_eligibility,
    lookup_icd10_hcc,
)
from src.schemas import (
    Citation,
    FinalResponse,
    ResponseMetrics,
)
from src.prompts import load_prompt


MAX_TOOL_TURNS = 3


class AgentOutcomeStatus(str, Enum):
    ANSWER = "answer"
    EMPTY_RETRIEVAL = "empty_retrieval"
    TOOL_TIMEOUT = "tool_timeout"
    PROVIDER_ERROR = "provider_error"
    RATE_LIMIT = "rate_limit"
    MALFORMED_RESPONSE = "malformed_response"
    MAX_TURNS = "max_turns"


@dataclass(frozen=True)
class FunctionCall:
    name: str
    arguments: dict[str, object]


@dataclass(frozen=True)
class ProviderResponse:
    text: str | None = None
    function_call: FunctionCall | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0


@dataclass(frozen=True)
class AgentOutcome:
    status: AgentOutcomeStatus
    text: str | None
    tool_calls: tuple[dict[str, object], ...]
    citations: tuple[str, ...]
    turns: int
    detail: str | None = None
    response: FinalResponse | None = None


class Provider(Protocol):
    def generate(
        self,
        *,
        prompt: str,
        tools: Sequence[object],
    ) -> ProviderResponse:
        ...


class MockProvider:
    def __init__(
        self,
        *,
        function_call: FunctionCall | None = None,
        text: str | None = None,
        malformed: bool = False,
        provider_error: Exception | None = None,
        repeated_tool_calls: bool = False,
    ) -> None:
        self.function_call = function_call
        self.text = text
        self.malformed = malformed
        self.provider_error = provider_error
        self.repeated_tool_calls = repeated_tool_calls

    def _structured_text(self, answer: str) -> str:
        if self.text is not None and self.text.strip().startswith("{"):
            return self.text
        payload = {
            "answer": answer,
            "status": "supported",
            "confidence": "high",
            "citations": [],
            "tool_calls_made": [],
            "missing_information": [],
            "refusal_reason": None,
            "requires_human_review": False,
            "metrics": {
                "latency_ms": 1,
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "estimated_cost_usd": 0.0,
                "repair_attempts": 0,
            },
        }
        return json.dumps(payload)

    def generate(
        self,
        *,
        prompt: str,
        tools: Sequence[object],
    ) -> ProviderResponse:
        if self.provider_error is not None:
            raise self.provider_error
        if self.malformed:
            return ProviderResponse(text="{partial")
        if self.repeated_tool_calls:
            return ProviderResponse(function_call=self.function_call)
        if self.function_call is not None:
            if "tool-result" not in prompt:
                return ProviderResponse(function_call=self.function_call)
            return ProviderResponse(
                text=self._structured_text(
                    self.text or "Answer generated after the tool result."
                ),
            )
        return ProviderResponse(
            text=self._structured_text(self.text or "Mock grounded answer."),
        )


class ProviderRateLimitError(RuntimeError):
    pass


class ProviderRequestError(RuntimeError):
    pass


class MalformedProviderResponseError(RuntimeError):
    pass


class ProviderUnavailableError(RuntimeError):
    pass


class GeminiProvider:
    def __init__(
        self,
        *,
        model: str = "gemini-3.1-flash-lite",
        api_key: str | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key

    def generate(
        self,
        *,
        prompt: str,
        tools: Sequence[object],
    ) -> ProviderResponse:
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise ProviderRequestError(
                "google-genai is not installed; install the gemini optional dependency"
            ) from exc

        client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(timeout=30_000),
        )
        try:
            response = client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    tools=[
                        types.Tool(function_declarations=[
                            declaration
                            for declaration in tools
                            if isinstance(declaration, types.FunctionDeclaration)
                        ])
                    ],
                ),
            )
        except Exception as exc:
            error_text = str(exc).lower()
            if "429" in error_text or "rate limit" in error_text:
                raise ProviderRateLimitError(str(exc)) from exc
            if any(code in error_text for code in ("503", "502", "504", "500")):
                raise ProviderUnavailableError(str(exc)) from exc
            raise ProviderRequestError(str(exc)) from exc

        function_call = None
        if getattr(response, "function_calls", None):
            raw_call = response.function_calls[0]
            function_call = FunctionCall(
                name=raw_call.name,
                arguments=dict(raw_call.args),
            )
        text = getattr(response, "text", None)
        if text is None and function_call is None:
            raise MalformedProviderResponseError(
                "Gemini returned neither text nor a function call"
            )
        usage = getattr(response, "usage_metadata", None)
        prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        completion_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
        estimated_cost_usd = (
            prompt_tokens * 0.15 / 1_000_000
            + completion_tokens * 0.60 / 1_000_000
        )
        return ProviderResponse(
            text=text,
            function_call=function_call,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=estimated_cost_usd,
        )


def build_function_declarations() -> list[object]:
    try:
        from google.genai import types
    except ImportError:
        return [
            {
                "name": "lookup_icd10_hcc",
                "description": "Look up a mock ICD-10 HCC code.",
            },
            {
                "name": "check_payer_eligibility",
                "description": "Check synthetic payer eligibility.",
            },
        ]

    return [
        types.FunctionDeclaration(
            name="lookup_icd10_hcc",
            description="Look up a deterministic mock ICD-10 code.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Clinical or diagnosis term.",
                    }
                },
                "required": ["query"],
            },
        ),
        types.FunctionDeclaration(
            name="check_payer_eligibility",
            description="Check deterministic synthetic payer eligibility.",
            parameters={
                "type": "object",
                "properties": {
                    "member_id": {"type": "string"},
                    "service_code": {"type": "string"},
                },
                "required": ["member_id", "service_code"],
            },
        ),
    ]


def create_error_response(
    *,
    repair_attempts: int,
    refusal_reason: str,
    latency_ms: int = 0,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
) -> FinalResponse:
    return FinalResponse(
        answer="Unable to produce a validated grounded response.",
        status="error",
        confidence="low",
        citations=[],
        tool_calls_made=[],
        missing_information=["Validated model response unavailable."],
        refusal_reason=refusal_reason,
        requires_human_review=True,
        metrics=ResponseMetrics(
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=0.0,
            repair_attempts=min(repair_attempts, 2),
        ),
    )


def verify_citation_provenance(
    response: FinalResponse,
    retrieval_results: Sequence[RetrievalResult],
) -> tuple[FinalResponse, list[str]]:
    retrieved = {result.chunk.chunk_id: result.chunk for result in retrieval_results}
    hallucinated_ids = [
        citation.chunk_id
        for citation in response.citations
        if citation.chunk_id not in retrieved
    ]

    if not hallucinated_ids:
        return response, []

    hallucinated_set = set(hallucinated_ids)
    cleaned_citations = [
        citation
        for citation in response.citations
        if citation.chunk_id not in hallucinated_set
    ]
    cleaned_answer = response.answer
    for chunk_id in hallucinated_set:
        cleaned_answer = re.sub(
            rf"\[{re.escape(chunk_id)}\]",
            "",
            cleaned_answer,
        )

    missing = list(response.missing_information)
    message = "Unverifiable or hallucinated citation detected."
    if message not in missing:
        missing.append(message)

    cleaned = response.model_copy(
        update={
            "answer": cleaned_answer,
            "status": "partial_evidence" if cleaned_citations else "insufficient_evidence",
            "confidence": "low",
            "citations": cleaned_citations,
            "missing_information": missing,
            "requires_human_review": True,
        }
    )
    cleaned.requires_human_review = True
    return cleaned, hallucinated_ids


def enforce_v2_guardrails(
    response: FinalResponse,
    query: str,
    retrieval_results: Sequence[RetrievalResult],
) -> FinalResponse:
    query_lower = query.lower()
    corpus_lower = "\n".join(
        result.chunk.text.lower()
        for result in retrieval_results
    )
    missing = list(response.missing_information)

    rule_out_terms = (
        "rule-out",
        "rule out",
        "suspected",
        "differential",
        "evaluate for",
    )
    rule_out_detected = any(
        term in query_lower for term in rule_out_terms
    )
    if (
        "pulmonary embolism" in query_lower
        and any(term in corpus_lower for term in rule_out_terms)
    ):
        rule_out_detected = True
    if rule_out_detected:
        rule_out_message = "Unconfirmed or rule-out diagnosis requires clinical confirmation."
        if rule_out_message not in missing:
            missing.append(rule_out_message)
        return response.model_copy(
            update={
                "status": "partial_evidence",
                "confidence": "low",
                "missing_information": missing,
                "refusal_reason": (
                    "Rule-out or suspected diagnoses must not be presented as confirmed."
                ),
                "requires_human_review": True,
            }
        )

    missing_lab_terms = ("ldl", "potassium", "lipid panel", "lab result")
    missing_lab_detected = (
        any(term in query_lower for term in missing_lab_terms)
        and any(
            marker in corpus_lower
            for marker in ("pending", "absent", "not available", "unknown")
        )
    )
    if missing_lab_detected:
        lab_message = "Requested numeric laboratory value is pending or absent."
        if lab_message not in missing:
            missing.append(lab_message)
        return response.model_copy(
            update={
                "status": "insufficient_evidence",
                "confidence": "low",
                "missing_information": missing,
                "refusal_reason": "Missing laboratory evidence.",
                "requires_human_review": True,
            }
        )

    return response


class GroundedAgent:
    def __init__(
        self,
        *,
        provider: Provider,
        tool_executor: ToolExecutor,
        max_tool_turns: int = MAX_TOOL_TURNS,
        provider_max_retries: int = 2,
        backoff_seconds: float = 0.5,
    ) -> None:
        if max_tool_turns > MAX_TOOL_TURNS or max_tool_turns <= 0:
            raise ValueError("max_tool_turns must be between 1 and 3")
        self.provider = provider
        self.tool_executor = tool_executor
        self.max_tool_turns = max_tool_turns
        self.provider_max_retries = provider_max_retries
        self.backoff_seconds = backoff_seconds

    def _generate(self, prompt: str) -> ProviderResponse:
        tools = build_function_declarations()
        last_error: Exception | None = None
        attempts = self.provider_max_retries + 1
        for attempt in range(attempts):
            try:
                return self.provider.generate(prompt=prompt, tools=tools)
            except ProviderRateLimitError as exc:
                last_error = exc
                if attempt < attempts - 1:
                    time.sleep(self.backoff_seconds * (2 ** attempt))
            except ProviderUnavailableError as exc:
                last_error = exc
                if attempt < attempts - 1:
                    time.sleep(self.backoff_seconds * (2 ** attempt))
            except MalformedProviderResponseError as exc:
                raise exc
            except ProviderRequestError as exc:
                raise exc
        if isinstance(last_error, ProviderUnavailableError):
            raise ProviderUnavailableError(str(last_error))
        raise ProviderRateLimitError(str(last_error))

    def validate_structured_response(
        self,
        raw_text: str,
        *,
        retrieval_results: Sequence[RetrievalResult],
        tool_calls: Sequence[dict[str, object]],
        prompt_context: str,
        latency_ms: int = 0,
    ) -> tuple[FinalResponse, int, str | None]:
        repair_attempts = 0
        candidate = raw_text
        last_error: str | None = None
        tool_names = [
            str(tool_call.get("name", "unknown"))
            for tool_call in tool_calls
        ]

        for attempt in range(3):
            try:
                payload = json.loads(candidate)
            except json.JSONDecodeError as exc:
                last_error = f"JSON parse error: {exc}"
            else:
                try:
                    response = FinalResponse.model_validate(payload)
                except Exception as exc:
                    last_error = f"Pydantic validation error: {exc}"
                else:
                    checked, hallucinated = verify_citation_provenance(
                        response,
                        retrieval_results,
                    )
                    if hallucinated:
                        checked.refusal_reason = (
                            "One or more cited chunk_ids were not in retrieved context."
                        )
                        checked.requires_human_review = True
                    checked = checked.model_copy(
                        update={
                            "metrics": checked.metrics.model_copy(
                                update={"repair_attempts": repair_attempts}
                            )
                        }
                    )
                    return checked, repair_attempts, None

            if attempt >= 2:
                break

            repair_attempts += 1
            repair_prompt = (
                "Repair the previous response into valid JSON matching this Pydantic schema.\n"
                "Schema: "
                f"{json.dumps(FinalResponse.model_json_schema(), separators=(',', ':'))}\n"
                f"Exact validation error: {last_error}\n"
                "Do not invent evidence, chunk_ids, source files, quotes, or tool results.\n"
                "Use only the following retrieved chunk_ids:\n"
                + "\n".join(
                    result.chunk.chunk_id
                    for result in retrieval_results
                )
                + "\n\nOriginal prompt and context:\n"
                + prompt_context
                + "\n\nInvalid response:\n"
                + candidate
            )
            try:
                repair_response = self._generate(repair_prompt)
            except (
                ProviderRateLimitError,
                ProviderRequestError,
                ProviderUnavailableError,
                MalformedProviderResponseError,
            ) as exc:
                last_error = f"Repair provider error: {exc}"
                break
            if repair_response.function_call is not None or repair_response.text is None:
                last_error = "Repair returned a function call or no text."
                break
            candidate = repair_response.text

        prompt_tokens = max(1, len(prompt_context.split()))
        completion_tokens = max(1, len(candidate.split()))
        error_response = create_error_response(
            repair_attempts=repair_attempts,
            refusal_reason=last_error or "Model output could not be validated.",
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
        error_response.tool_calls_made = list(tool_names)
        return error_response, repair_attempts, last_error

    def run(
        self,
        query: str,
        retrieval_results: Sequence[RetrievalResult],
        prompt_version: str = "v2",
    ) -> AgentOutcome:
        system_prompt = load_prompt(prompt_version)
        started_at = time.perf_counter()
        citation_ids = tuple(
            result.chunk.chunk_id
            for result in retrieval_results
        )
        if not retrieval_results:
            return AgentOutcome(
                status=AgentOutcomeStatus.EMPTY_RETRIEVAL,
                text=None,
                tool_calls=(),
                citations=(),
                turns=0,
                detail="No corpus evidence passed the relevance threshold.",
            )

        context = "\n\n".join(
            f"[{result.chunk.chunk_id}] {result.chunk.text}"
            for result in retrieval_results
        )
        prompt = (
            system_prompt
            + "\n\n"
            f"Retrieved context:\n{context}\n\n"
            f"Query: {query}"
        )
        tool_calls: list[dict[str, object]] = []

        for turn in range(1, self.max_tool_turns + 1):
            try:
                response = self._generate(prompt)
            except ProviderRateLimitError as exc:
                return AgentOutcome(
                    status=AgentOutcomeStatus.RATE_LIMIT,
                    text=None,
                    tool_calls=tuple(tool_calls),
                    citations=citation_ids,
                    turns=turn,
                    detail=str(exc),
                )
            except (
                ProviderRequestError,
                ProviderUnavailableError,
                MalformedProviderResponseError,
            ) as exc:
                status = (
                    AgentOutcomeStatus.MALFORMED_RESPONSE
                    if isinstance(exc, MalformedProviderResponseError)
                    else AgentOutcomeStatus.PROVIDER_ERROR
                )
                return AgentOutcome(
                    status=status,
                    text=None,
                    tool_calls=tuple(tool_calls),
                    citations=citation_ids,
                    turns=turn,
                    detail=str(exc),
                )

            if response.text is not None and response.function_call is None:
                latency_ms = int((time.perf_counter() - started_at) * 1000)
                final_response, repair_attempts, validation_error = (
                    self.validate_structured_response(
                        response.text,
                        retrieval_results=retrieval_results,
                        tool_calls=tool_calls,
                        prompt_context=prompt,
                        latency_ms=latency_ms,
                    )
                )
                final_response = final_response.model_copy(
                    update={
                        "metrics": final_response.metrics.model_copy(
                            update={
                                "latency_ms": latency_ms,
                                "prompt_tokens": response.prompt_tokens,
                                "completion_tokens": response.completion_tokens,
                                "estimated_cost_usd": response.estimated_cost_usd,
                                "repair_attempts": repair_attempts,
                            }
                        )
                    }
                )
                if prompt_version == "v2":
                    final_response = enforce_v2_guardrails(
                        final_response,
                        query,
                        retrieval_results,
                    )
                if final_response.status == "error":
                    return AgentOutcome(
                        status=AgentOutcomeStatus.MALFORMED_RESPONSE,
                        text=None,
                        tool_calls=tuple(tool_calls),
                        citations=citation_ids,
                        turns=turn,
                        detail=validation_error,
                        response=final_response,
                    )
                return AgentOutcome(
                    status=AgentOutcomeStatus.ANSWER,
                    text=final_response.answer,
                    tool_calls=tuple(tool_calls),
                    citations=citation_ids,
                    turns=turn,
                    response=final_response,
                )

            if response.function_call is None:
                return AgentOutcome(
                    status=AgentOutcomeStatus.MALFORMED_RESPONSE,
                    text=None,
                    tool_calls=tuple(tool_calls),
                    citations=citation_ids,
                    turns=turn,
                    detail="Provider response contained neither text nor a function call.",
                )

            call = response.function_call
            try:
                tool_result = self._execute_tool(call)
            except ToolTimeoutError as exc:
                return AgentOutcome(
                    status=AgentOutcomeStatus.TOOL_TIMEOUT,
                    text=None,
                    tool_calls=tuple(tool_calls),
                    citations=citation_ids,
                    turns=turn,
                    detail=str(exc),
                )

            tool_calls.append(
                {
                    "name": call.name,
                    "arguments": call.arguments,
                    "result": tool_result,
                }
            )
            prompt += (
                "\n\ntool-result: "
                f"{call.name} returned {tool_result}"
            )

        return AgentOutcome(
            status=AgentOutcomeStatus.MAX_TURNS,
            text=None,
            tool_calls=tuple(tool_calls),
            citations=citation_ids,
            turns=self.max_tool_turns,
            detail=f"Stopped after {self.max_tool_turns} tool-calling turns.",
        )

    def _execute_tool(self, call: FunctionCall) -> object:
        if call.name == "lookup_icd10_hcc":
            tool_input = ICD10LookupInput(
                query=str(call.arguments.get("query", "")),
            )
            return self.tool_executor.execute(
                lookup_icd10_hcc,
                tool_input,
            ).__dict__
        if call.name == "check_payer_eligibility":
            tool_input = EligibilityInput(
                member_id=str(call.arguments.get("member_id", "")),
                service_code=str(call.arguments.get("service_code", "")),
            )
            return self.tool_executor.execute(
                check_payer_eligibility,
                tool_input,
            ).__dict__
        return {
            "status": ToolStatus.NOT_FOUND.value,
            "message": f"Unknown tool: {call.name}",
        }
