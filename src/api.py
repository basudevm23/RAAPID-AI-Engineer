from __future__ import annotations

import json
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from src.agent import (
    AgentOutcome,
    AgentOutcomeStatus,
    GeminiProvider,
    GroundedAgent,
    MockProvider,
)
from src.corpus import load_corpus
from src.retrieval import HybridRetriever
from src.schemas import FinalResponse, ResponseMetrics
from src.tools import ToolExecutor
from src.prompts import UnknownPromptVersionError


LOGGER = logging.getLogger("raapid.api")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
load_dotenv(PROJECT_ROOT / ".env")


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    patient_id: str | None = None
    prompt_version: Literal["v1", "v2"] = "v2"


class APIError(BaseModel):
    error_code: str
    message: str
    request_id: str


class HealthResponse(BaseModel):
    status: Literal["healthy", "degraded"]


class ReadyResponse(BaseModel):
    ready: bool
    corpus_indexed: bool
    provider_mode: str


def structured_log(event: str, request_id: str, **fields: object) -> None:
    safe_fields = {
        key: value
        for key, value in fields.items()
        if key not in {
            "document_text",
            "raw_prompt",
            "prompt",
            "phi",
            "patient_id",
            "api_key",
            "query",
        }
    }
    LOGGER.info(
        json.dumps(
            {
                "event": event,
                "request_id": request_id,
                **safe_fields,
            },
            sort_keys=True,
            default=str,
        )
    )


def outcome_to_response(
    outcome: AgentOutcome,
    *,
    latency_ms: int,
) -> FinalResponse:
    if outcome.response is not None:
        return outcome.response

    refusal_reasons = {
        AgentOutcomeStatus.EMPTY_RETRIEVAL:
            "No retrieved corpus evidence passed the relevance threshold.",
        AgentOutcomeStatus.TOOL_TIMEOUT:
            "A required mock tool timed out.",
        AgentOutcomeStatus.PROVIDER_ERROR:
            "The provider request could not be completed.",
        AgentOutcomeStatus.RATE_LIMIT:
            "The provider was rate limited.",
        AgentOutcomeStatus.MALFORMED_RESPONSE:
            "The provider returned a malformed or unvalidated response.",
        AgentOutcomeStatus.MAX_TURNS:
            "The agent reached the maximum tool-calling turn limit.",
    }
    status = (
        "insufficient_evidence"
        if outcome.status == AgentOutcomeStatus.EMPTY_RETRIEVAL
        else "error"
    )
    return FinalResponse(
        answer="Unable to answer because supporting evidence or processing completed unsuccessfully.",
        status=status,
        confidence="low",
        citations=[],
        tool_calls_made=[
            str(tool_call.get("name", "unknown"))
            for tool_call in outcome.tool_calls
        ],
        missing_information=[
            refusal_reasons.get(outcome.status, "Required processing did not complete.")
        ],
        refusal_reason=refusal_reasons.get(
            outcome.status,
            outcome.detail,
        ),
        requires_human_review=True,
        metrics=ResponseMetrics(
            latency_ms=latency_ms,
            prompt_tokens=0,
            completion_tokens=0,
            estimated_cost_usd=0.0,
            repair_attempts=0,
        ),
    )


class ClinicalService:
    def __init__(
        self,
        *,
        retriever: HybridRetriever,
        agent: GroundedAgent,
        provider_mode: str,
    ) -> None:
        self.retriever = retriever
        self.agent = agent
        self.provider_mode = provider_mode

    def query(self, request: QueryRequest) -> tuple[FinalResponse, AgentOutcome]:
        retrieval_results = self.retriever.retrieve(
            request.query,
            top_k=5,
        )
        try:
            outcome = self.agent.run(
                request.query,
                retrieval_results,
                prompt_version=request.prompt_version,
            )
        except UnknownPromptVersionError as exc:
            raise ValueError(str(exc)) from exc
        latency_ms = 0
        if outcome.response is not None:
            latency_ms = outcome.response.metrics.latency_ms
        return outcome_to_response(outcome, latency_ms=latency_ms), outcome


def provider_from_environment() -> tuple[object, str]:
    provider_mode = os.getenv("LLM_PROVIDER", "").strip().lower()
    api_key = os.getenv("GEMINI_API_KEY")
    if provider_mode in {"gemini", "live"} or (
        provider_mode == "" and bool(api_key)
    ):
        return (
            GeminiProvider(
                model=os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"),
                api_key=api_key,
            ),
            "gemini",
        )
    return MockProvider(), "mock"


def build_service() -> ClinicalService:
    chunks = load_corpus(DATA_DIR)
    retriever = HybridRetriever(chunks, relevance_threshold=0.12)
    provider, provider_mode = provider_from_environment()
    timeout_seconds = float(os.getenv("TOOL_TIMEOUT_SECONDS", "2.0"))
    simulate_timeout = os.getenv(
        "SIMULATE_TOOL_TIMEOUT",
        "false",
    ).strip().lower() in {"1", "true", "yes"}
    agent = GroundedAgent(
        provider=provider,
        tool_executor=ToolExecutor(
            timeout_seconds=timeout_seconds,
            simulate_timeout=simulate_timeout,
        ),
    )
    return ClinicalService(
        retriever=retriever,
        agent=agent,
        provider_mode=provider_mode,
    )


def create_app(
    *,
    service: ClinicalService | None = None,
) -> FastAPI:
    app = FastAPI(title="RAAPID Grounded Clinical API", version="0.1.0")
    app.state.service = service or build_service()

    @app.middleware("http")
    async def request_logging(request: Request, call_next):
        request_id = str(uuid.uuid4())
        request.state.request_id = request_id
        started_at = time.perf_counter()
        response = await call_next(request)
        latency_ms = int((time.perf_counter() - started_at) * 1000)
        response.headers["X-Request-ID"] = request_id
        structured_log(
            "http_request",
            request_id,
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            latency_ms=latency_ms,
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request,
        exc: RequestValidationError,
    ):
        request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        structured_log(
            "request_validation_error",
            request_id,
            method=request.method,
            path=request.url.path,
        )
        body = APIError(
            error_code="validation_error",
            message="The request payload is invalid.",
            request_id=request_id,
        )
        return JSONResponse(
            status_code=422,
            content=body.model_dump(),
            headers={"X-Request-ID": request_id},
        )

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(status="healthy")

    @app.get("/ready", response_model=ReadyResponse)
    async def ready() -> ReadyResponse:
        service = app.state.service
        return ReadyResponse(
            ready=True,
            corpus_indexed=bool(service.retriever.chunks),
            provider_mode=service.provider_mode,
        )

    @app.post("/query", response_model=FinalResponse)
    async def query(payload: QueryRequest, http_request: Request) -> FinalResponse:
        request_id = getattr(http_request.state, "request_id", str(uuid.uuid4()))
        service = app.state.service
        started_at = time.perf_counter()
        response, outcome = service.query(payload)
        latency_ms = int((time.perf_counter() - started_at) * 1000)
        structured_log(
            "query_completed",
            request_id,
            prompt_version=payload.prompt_version,
            outcome=outcome.status.value,
            latency_ms=latency_ms,
            turn_count=outcome.turns,
        )
        return response

    return app
