from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Mapping
from typing import Any

import httpx
from pydantic import ValidationError

from nubra_client.exceptions import (
    BudgetExceededError,
    ClientError,
    InvalidRequestError,
    InvalidResponseError,
    PlannerError,
    RateLimitedError,
    ServerError,
    ServiceUnavailableError,
    TransportError,
    UpstreamError,
    UpstreamTimeoutError,
)
from nubra_client.models import PlanRequest, PlanResponse

RETRYABLE_STATUS_CODES = frozenset({408, 429, 502, 503, 504})
ERROR_TYPES: dict[str, type[PlannerError]] = {
    "invalid_request": InvalidRequestError,
    "budget_exceeded": BudgetExceededError,
    "rate_limited": RateLimitedError,
    "upstream_timeout": UpstreamTimeoutError,
    "upstream_error": UpstreamError,
    "service_unavailable": ServiceUnavailableError,
    "internal_error": ServerError,
}


def _validate_client_options(
    timeout: float,
    max_retries: int,
    retry_backoff_seconds: float,
    max_backoff_seconds: float,
) -> None:
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError("max_retries must be a non-negative integer")
    if not math.isfinite(retry_backoff_seconds) or retry_backoff_seconds < 0:
        raise ValueError("retry_backoff_seconds must be finite and non-negative")
    if not math.isfinite(max_backoff_seconds) or max_backoff_seconds < 0:
        raise ValueError("max_backoff_seconds must be finite and non-negative")


def _retry_delay(
    attempt: int,
    headers: Mapping[str, str],
    *,
    retry_backoff_seconds: float,
    max_backoff_seconds: float,
) -> float:
    retry_after = headers.get("Retry-After")
    if retry_after is not None:
        try:
            delay = float(retry_after)
        except ValueError:
            delay = -1
        if math.isfinite(delay) and delay >= 0:
            return min(delay, max_backoff_seconds)
    exponential = retry_backoff_seconds * (2.0 ** min(attempt, 60))
    return min(exponential, max_backoff_seconds)


def _response_error(response: httpx.Response) -> PlannerError:
    try:
        payload = response.json()
    except ValueError:
        payload = None
    error: Any = payload.get("error") if isinstance(payload, dict) else None
    error_type = error.get("type") if isinstance(error, dict) else None
    message = error.get("message") if isinstance(error, dict) else None
    if not isinstance(error_type, str):
        error_type = f"http_{response.status_code}"
    if not isinstance(message, str):
        message = f"Planner API returned HTTP {response.status_code}"

    exception_type = ERROR_TYPES.get(error_type)
    if exception_type is None:
        if response.status_code == 429:
            exception_type = RateLimitedError
        elif response.status_code == 402:
            exception_type = BudgetExceededError
        elif response.status_code == 422:
            exception_type = InvalidRequestError
        elif response.status_code == 504:
            exception_type = UpstreamTimeoutError
        elif response.status_code == 502:
            exception_type = UpstreamError
        elif response.status_code == 503:
            exception_type = ServiceUnavailableError
        elif response.status_code >= 500:
            exception_type = ServerError
        else:
            exception_type = ClientError
    return exception_type(
        message,
        status_code=response.status_code,
        error_type=error_type,
    )


def _response_model(response: httpx.Response) -> PlanResponse:
    try:
        payload = response.json()
        return PlanResponse.model_validate(payload)
    except (ValueError, ValidationError) as error:
        raise InvalidResponseError(
            "Planner API returned a response outside the PlanResponse schema",
            status_code=response.status_code,
            error_type="invalid_response",
        ) from error


class PlannerClient:
    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        *,
        timeout: float = 120.0,
        max_retries: int = 2,
        retry_backoff_seconds: float = 0.25,
        max_backoff_seconds: float = 4.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        _validate_client_options(
            timeout,
            max_retries,
            retry_backoff_seconds,
            max_backoff_seconds,
        )
        self._http = httpx.Client(
            base_url=base_url,
            timeout=timeout,
            transport=transport,
        )
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.max_backoff_seconds = max_backoff_seconds

    def plan(
        self,
        scenario: str,
        max_cost_usd: float | None = None,
    ) -> PlanResponse:
        payload = PlanRequest(
            scenario=scenario,
            max_cost_usd=max_cost_usd,
        ).model_dump(exclude_none=True)
        for attempt in range(self.max_retries + 1):
            try:
                response = self._http.post("/v1/plan", json=payload)
            except (httpx.TimeoutException, httpx.TransportError) as error:
                if attempt < self.max_retries:
                    time.sleep(
                        _retry_delay(
                            attempt,
                            {},
                            retry_backoff_seconds=self.retry_backoff_seconds,
                            max_backoff_seconds=self.max_backoff_seconds,
                        )
                    )
                    continue
                raise TransportError(
                    "Could not complete the request to the Planner API"
                ) from error
            if response.status_code == 200:
                return _response_model(response)
            error = _response_error(response)
            if isinstance(error, BudgetExceededError):
                raise error
            if response.status_code not in RETRYABLE_STATUS_CODES or attempt >= self.max_retries:
                raise error
            time.sleep(
                _retry_delay(
                    attempt,
                    response.headers,
                    retry_backoff_seconds=self.retry_backoff_seconds,
                    max_backoff_seconds=self.max_backoff_seconds,
                )
            )
        raise RuntimeError("Planner retry loop exited unexpectedly")

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> PlannerClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class AsyncPlannerClient:
    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        *,
        timeout: float = 120.0,
        max_retries: int = 2,
        retry_backoff_seconds: float = 0.25,
        max_backoff_seconds: float = 4.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        _validate_client_options(
            timeout,
            max_retries,
            retry_backoff_seconds,
            max_backoff_seconds,
        )
        self._http = httpx.AsyncClient(
            base_url=base_url,
            timeout=timeout,
            transport=transport,
        )
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.max_backoff_seconds = max_backoff_seconds

    async def plan(
        self,
        scenario: str,
        max_cost_usd: float | None = None,
    ) -> PlanResponse:
        payload = PlanRequest(
            scenario=scenario,
            max_cost_usd=max_cost_usd,
        ).model_dump(exclude_none=True)
        for attempt in range(self.max_retries + 1):
            try:
                response = await self._http.post("/v1/plan", json=payload)
            except (httpx.TimeoutException, httpx.TransportError) as error:
                if attempt < self.max_retries:
                    await asyncio.sleep(
                        _retry_delay(
                            attempt,
                            {},
                            retry_backoff_seconds=self.retry_backoff_seconds,
                            max_backoff_seconds=self.max_backoff_seconds,
                        )
                    )
                    continue
                raise TransportError(
                    "Could not complete the request to the Planner API"
                ) from error
            if response.status_code == 200:
                return _response_model(response)
            error = _response_error(response)
            if isinstance(error, BudgetExceededError):
                raise error
            if response.status_code not in RETRYABLE_STATUS_CODES or attempt >= self.max_retries:
                raise error
            await asyncio.sleep(
                _retry_delay(
                    attempt,
                    response.headers,
                    retry_backoff_seconds=self.retry_backoff_seconds,
                    max_backoff_seconds=self.max_backoff_seconds,
                )
            )
        raise RuntimeError("Planner retry loop exited unexpectedly")

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> AsyncPlannerClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()
