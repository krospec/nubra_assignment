from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PlanRequest(StrictModel):
    scenario: str = Field(min_length=10, max_length=5000)
    max_cost_usd: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    @field_validator("scenario", mode="before")
    @classmethod
    def trim_and_validate_scenario(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("scenario must be a string")
        return value.strip()


class Citation(StrictModel):
    document: str
    page: int | None
    quote: str


class PlanItem(StrictModel):
    step: str
    why: str
    citations: list[Citation]


class NotAllowedItem(StrictModel):
    what: str
    alternative: str
    citations: list[Citation]


class OpenQuestion(StrictModel):
    question: str
    why_unclear: str


class ModelUsage(StrictModel):
    step: str
    model: str


class Usage(StrictModel):
    cost_usd: float
    input_tokens: int
    output_tokens: int
    latency_ms: int
    models: list[ModelUsage]


class PlanResponse(StrictModel):
    plan: list[PlanItem]
    not_allowed: list[NotAllowedItem]
    open_questions: list[OpenQuestion]
    usage: Usage
