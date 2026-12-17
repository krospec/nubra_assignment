from __future__ import annotations

import logging
import math
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Protocol

from dotenv import load_dotenv
from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from llm.gateway import (
    BudgetExceededError,
    ConfigurationError,
    GatewayError,
    LLMGateway,
    RateLimitedError,
    UpstreamTimeoutError,
    apply_selected_routes,
)
from llm.pipeline import CompliancePipeline, PipelineError, load_settings

logger = logging.getLogger(__name__)

# Load environment variables from .env file
load_dotenv()


class ServiceUnavailableError(RuntimeError):
    pass


class PipelineRunner(Protocol):
    def run(self, scenario: str, *, max_cost_usd: float | None = None) -> dict[str, Any]: ...


class StrictResponseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scenario: str = Field(min_length=10, max_length=5000)
    max_cost_usd: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    @field_validator("scenario", mode="before")
    @classmethod
    def trim_scenario(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("scenario must be a string")
        return value.strip()

    @field_validator("max_cost_usd", mode="before")
    @classmethod
    def reject_bool_max_cost(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("max_cost_usd must be a number")
        return value


class CitationResponse(StrictResponseModel):
    document: str
    page: int | None
    quote: str


class PlanItemResponse(StrictResponseModel):
    step: str
    why: str
    citations: list[CitationResponse]


class NotAllowedResponse(StrictResponseModel):
    what: str
    alternative: str
    citations: list[CitationResponse]


class OpenQuestionResponse(StrictResponseModel):
    question: str
    why_unclear: str


class ModelUsageResponse(StrictResponseModel):
    step: str
    model: str


class UsageResponse(StrictResponseModel):
    cost_usd: float = Field(ge=0, allow_inf_nan=False)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    latency_ms: int = Field(ge=0)
    models: list[ModelUsageResponse]


class PlanResponse(StrictResponseModel):
    plan: list[PlanItemResponse]
    not_allowed: list[NotAllowedResponse]
    open_questions: list[OpenQuestionResponse]
    usage: UsageResponse


def _positive_budget_from_env(name: str) -> float | None:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return None
    try:
        budget = float(value)
    except ValueError as error:
        raise ConfigurationError(f"{name} must be a number") from error
    if not math.isfinite(budget) or budget <= 0:
        raise ConfigurationError(f"{name} must be a finite positive number")
    return budget


def _error_response(
    error_type: str,
    message: str,
    status_code: int,
    *,
    request_cost_usd: float | None = None,
) -> JSONResponse:
    headers: dict[str, str] = {}
    if (
        isinstance(request_cost_usd, (int, float))
        and not isinstance(request_cost_usd, bool)
        and math.isfinite(request_cost_usd)
        and request_cost_usd >= 0
    ):
        headers["X-Request-Cost-USD"] = f"{request_cost_usd:.8f}"
    return JSONResponse(
        status_code=status_code,
        content={"error": {"type": error_type, "message": message}},
        headers=headers,
    )


def create_app(
    pipeline: PipelineRunner | None = None,
    *,
    project_root: Path | None = None,
) -> FastAPI:
    root = project_root or Path(__file__).resolve().parents[1]
    models_path = root / "config" / "models.yaml"
    search_path = root / "config" / "search.yaml"
    pipeline_config_path = root / "config" / "pipeline.yaml"
    pipeline_settings = load_settings(pipeline_config_path)
    request_cap = (
        _positive_budget_from_env("PER_REQUEST_CAP_USD")
        or pipeline_settings.per_request_cap_usd
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        gateway: LLMGateway | None = None
        try:
            if pipeline is None:
                gateway = LLMGateway(
                    models_path,
                    total_budget_usd=_positive_budget_from_env("TOTAL_BUDGET_USD"),
                )
                apply_selected_routes(
                    gateway.config,
                    root / "config" / "selected.yaml",
                )
                app.state.pipeline = CompliancePipeline.from_project(
                    gateway,
                    index_directory=root / "data" / "index",
                    search_config_path=search_path,
                    settings_path=pipeline_config_path,
                )
            else:
                app.state.pipeline = pipeline
            yield
        finally:
            if pipeline is None:
                app.state.pipeline = None
            if gateway is not None:
                gateway.close()

    app = FastAPI(title="Nubra Compliance Planner", lifespan=lifespan)
    app.state.pipeline = pipeline
    app.state.per_request_cap_usd = request_cap

    @app.middleware("http")
    async def attach_request_id(request: Request, call_next: Any):
        request_id = uuid.uuid4().hex
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["x-request-id"] = request_id
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request_handler(
        request: Request,
        error: RequestValidationError,
    ) -> JSONResponse:
        details = "; ".join(
            f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
            for item in error.errors()
        )
        return _error_response("invalid_request", details, 422, request_cost_usd=0.0)

    @app.exception_handler(BudgetExceededError)
    async def budget_error_handler(_: Request, error: BudgetExceededError) -> JSONResponse:
        return _error_response(
            "budget_exceeded",
            str(error),
            402,
            request_cost_usd=getattr(error, "request_cost_usd", None),
        )

    @app.exception_handler(RateLimitedError)
    async def rate_limit_error_handler(_: Request, error: RateLimitedError) -> JSONResponse:
        return _error_response(
            "rate_limited",
            str(error),
            429,
            request_cost_usd=getattr(error, "request_cost_usd", None),
        )

    @app.exception_handler(UpstreamTimeoutError)
    async def timeout_error_handler(_: Request, error: UpstreamTimeoutError) -> JSONResponse:
        return _error_response(
            "upstream_timeout",
            str(error),
            504,
            request_cost_usd=getattr(error, "request_cost_usd", None),
        )

    @app.exception_handler(ConfigurationError)
    async def configuration_error_handler(
        _: Request,
        error: ConfigurationError,
    ) -> JSONResponse:
        return _error_response(
            "service_unavailable",
            str(error),
            503,
            request_cost_usd=getattr(error, "request_cost_usd", None),
        )

    @app.exception_handler(GatewayError)
    async def gateway_error_handler(_: Request, error: GatewayError) -> JSONResponse:
        return _error_response(
            "upstream_error",
            str(error),
            502,
            request_cost_usd=getattr(error, "request_cost_usd", None),
        )

    @app.exception_handler(PipelineError)
    async def pipeline_error_handler(_: Request, error: PipelineError) -> JSONResponse:
        return _error_response(
            "upstream_error",
            str(error),
            502,
            request_cost_usd=error.request_cost_usd,
        )

    @app.exception_handler(ServiceUnavailableError)
    async def service_unavailable_handler(
        _: Request,
        error: ServiceUnavailableError,
    ) -> JSONResponse:
        return _error_response(
            "service_unavailable",
            str(error),
            503,
            request_cost_usd=0.0,
        )

    @app.exception_handler(Exception)
    async def internal_error_handler(request: Request, error: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        logger.error(
            "Unhandled API error request_id=%s",
            request_id or "unknown",
            exc_info=(type(error), error, error.__traceback__),
        )
        response = _error_response(
            "internal_error",
            "An unexpected error occurred.",
            500,
            request_cost_usd=getattr(error, "request_cost_usd", None),
        )
        if request_id:
            response.headers["x-request-id"] = request_id
        return response

    @app.get("/health")
    def health(request: Request) -> dict[str, str]:
        if request.app.state.pipeline is None:
            raise ServiceUnavailableError("The compliance pipeline is not initialized")
        return {"status": "ok"}

    @app.post("/v1/plan", response_model=PlanResponse)
    def plan(
        request: Request,
        body: PlanRequest,
        response: Response,
    ) -> PlanResponse:
        active_pipeline: PipelineRunner | None = request.app.state.pipeline
        if active_pipeline is None:
            raise ServiceUnavailableError("The compliance pipeline is not initialized")
        cap = request.app.state.per_request_cap_usd
        effective_cap = (
            min(body.max_cost_usd, cap) if body.max_cost_usd is not None else cap
        )
        result = active_pipeline.run(body.scenario, max_cost_usd=effective_cap)
        try:
            validated = PlanResponse.model_validate(result)
        except ValidationError as error:
            pipeline_error = PipelineError(
                "The pipeline returned a response outside the API schema"
            )
            usage = result.get("usage") if isinstance(result, dict) else None
            if isinstance(usage, dict):
                cost = usage.get("cost_usd")
                if (
                    isinstance(cost, (int, float))
                    and not isinstance(cost, bool)
                    and math.isfinite(cost)
                    and cost >= 0
                ):
                    pipeline_error.request_cost_usd = float(cost)
            raise pipeline_error from error
        response.headers["X-Request-Cost-USD"] = f"{validated.usage.cost_usd:.8f}"
        return validated

    return app


app = create_app()