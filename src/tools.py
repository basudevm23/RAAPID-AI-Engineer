from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass
from enum import Enum
from typing import Callable, TypeVar


class ToolStatus(str, Enum):
    SUCCESS = "success"
    NOT_FOUND = "not_found"
    TIMEOUT = "timeout"


@dataclass(frozen=True)
class ICD10LookupInput:
    query: str


@dataclass(frozen=True)
class ICD10LookupOutput:
    status: ToolStatus
    code: str | None = None
    description: str | None = None
    message: str | None = None


@dataclass(frozen=True)
class EligibilityInput:
    member_id: str
    service_code: str


@dataclass(frozen=True)
class EligibilityOutput:
    status: ToolStatus
    eligible: bool | None = None
    message: str | None = None


ICD10_RECORDS = {
    "diabetes": {
        "code": "E11",
        "description": "Type 2 diabetes mellitus",
    },
    "diabetic retinopathy": {
        "code": "E11.319",
        "description": "Type 2 diabetes mellitus with unspecified diabetic retinopathy without macular edema",
    },
    "chronic kidney disease": {
        "code": "N18",
        "description": "Chronic kidney disease",
    },
}


def lookup_icd10_hcc(tool_input: ICD10LookupInput) -> ICD10LookupOutput:
    normalized = tool_input.query.strip().lower()
    if not normalized:
        return ICD10LookupOutput(
            status=ToolStatus.NOT_FOUND,
            message="Query is required.",
        )

    exact_match = ICD10_RECORDS.get(normalized)
    if exact_match is not None:
        return ICD10LookupOutput(
            status=ToolStatus.SUCCESS,
            code=exact_match["code"],
            description=exact_match["description"],
        )

    for key, record in sorted(
        ICD10_RECORDS.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        if key in normalized:
            return ICD10LookupOutput(
                status=ToolStatus.SUCCESS,
                code=record["code"],
                description=record["description"],
            )
    return ICD10LookupOutput(
        status=ToolStatus.NOT_FOUND,
        message=f"No mock ICD-10 result for: {tool_input.query}",
    )


ELIGIBILITY_RECORDS = {
    "MEMBER-001": {"eligible": True, "message": "Synthetic eligibility confirmed."},
    "MEMBER-002": {"eligible": False, "message": "Synthetic service is not eligible."},
}


def check_payer_eligibility(tool_input: EligibilityInput) -> EligibilityOutput:
    record = ELIGIBILITY_RECORDS.get(tool_input.member_id.strip().upper())
    if record is None:
        return EligibilityOutput(
            status=ToolStatus.NOT_FOUND,
            message="No synthetic eligibility record for this member.",
        )
    return EligibilityOutput(
        status=ToolStatus.SUCCESS,
        eligible=record["eligible"],
        message=record["message"],
    )


T = TypeVar("T")


class ToolExecutor:
    def __init__(
        self,
        *,
        timeout_seconds: float = 2.0,
        simulate_timeout: bool = False,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self.timeout_seconds = timeout_seconds
        self.simulate_timeout = simulate_timeout

    def execute(
        self,
        function: Callable[..., T],
        *args: object,
    ) -> T:
        if self.simulate_timeout:
            raise ToolTimeoutError("Mock tool timeout")

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(function, *args)
            try:
                return future.result(timeout=self.timeout_seconds)
            except TimeoutError as exc:
                future.cancel()
                raise ToolTimeoutError(
                    f"Tool timed out after {self.timeout_seconds} seconds"
                ) from exc


class ToolTimeoutError(TimeoutError):
    pass
