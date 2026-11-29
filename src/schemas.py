from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


ResponseStatus = Literal[
    "supported",
    "partial_evidence",
    "insufficient_evidence",
    "error",
]
Confidence = Literal["high", "medium", "low"]


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(min_length=1)
    source_file: str = Field(min_length=1)
    quote: str = Field(min_length=1)


class ResponseMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    latency_ms: int = Field(ge=0)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    estimated_cost_usd: float = Field(ge=0.0)
    repair_attempts: int = Field(ge=0, le=2)


class FinalResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    status: ResponseStatus
    confidence: Confidence
    citations: list[Citation]
    tool_calls_made: list[str]
    missing_information: list[str]
    refusal_reason: str | None = None
    requires_human_review: bool = False
    metrics: ResponseMetrics

    @model_validator(mode="after")
    def set_human_review_requirement(self) -> "FinalResponse":
        if (
            self.confidence != "high"
            or self.status != "supported"
            or bool(self.missing_information)
        ):
            self.requires_human_review = True
        return self
