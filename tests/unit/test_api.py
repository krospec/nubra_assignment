from __future__ import annotations

import asyncio
import os
import threading
import unittest
from typing import Any
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from api.main import _positive_budget_from_env, create_app
from llm.gateway import (
    BudgetExceededError,
    ConfigurationError,
    RateLimitedError,
    UpstreamTimeoutError,
)
from llm.pipeline import PipelineError


class FakePipeline:
    def __init__(self) -> None:
        self.calls: list[tuple[str, float | None]] = []
        self.error: Exception | None = None

    def run(
        self,
        scenario: str,
        *,
        max_cost_usd: float | None = None,
    ) -> dict[str, Any]:
        self.calls.append((scenario, max_cost_usd))
        if self.error is not None:
            raise self.error
        return {
            "plan": [
                {
                    "step": "Enable client-specific API access.",
                    "why": "The rule requires a unique key.",
                    "citations": [
                        {
                            "document": "01_SEBI_Retail-Algo.pdf",
                            "page": 3,
                            "quote": "unique client-specific API key",
                        }
                    ],
                }
            ],
            "not_allowed": [],
            "open_questions": [],
            "usage": {
                "cost_usd": 0.001,
                "input_tokens": 10,
                "output_tokens": 5,
                "latency_ms": 12,
                "models": [{"step": "understand", "model": "fake-model"}],
            },
        }


class BarrierPipeline(FakePipeline):
    def __init__(self, request_count: int) -> None:
        super().__init__()
        self.barrier = threading.Barrier(request_count)

    def run(
        self,
        scenario: str,
        *,
        max_cost_usd: float | None = None,
    ) -> dict[str, Any]:
        result = super().run(scenario, max_cost_usd=max_cost_usd)
        self.barrier.wait(timeout=10)
        return result


class APITests(unittest.TestCase):
    def test_blank_budget_environment_values_are_treated_as_unset(self) -> None:
        with patch.dict(os.environ, {"TOTAL_BUDGET_USD": "  "}):
            self.assertIsNone(_positive_budget_from_env("TOTAL_BUDGET_USD"))

    def test_health_and_plan_return_the_exact_success_contract(self) -> None:
        pipeline = FakePipeline()
        with patch.dict(os.environ, {"PER_REQUEST_CAP_USD": "0.05"}):
            app = create_app(pipeline)
            with TestClient(app) as client:
                health = client.get("/health")
                response = client.post(
                    "/v1/plan",
                    json={
                        "scenario": "  A broker is testing API access for retail clients.  ",
                        "max_cost_usd": 0.02,
                    },
                )

        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json(), {"status": "ok"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            set(response.json()),
            {"plan", "not_allowed", "open_questions", "usage"},
        )
        self.assertEqual(pipeline.calls, [("A broker is testing API access for retail clients.", 0.02)])
        self.assertTrue(response.headers.get("x-request-id"))

    def test_api_completes_25_concurrent_requests(self) -> None:
        request_count = 25
        pipeline = BarrierPipeline(request_count)

        async def send_requests() -> list[httpx.Response]:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://planner.test",
            ) as client:
                return await asyncio.gather(
                    *(
                        client.post(
                            "/v1/plan",
                            json={"scenario": "A broker is testing concurrent API access."},
                        )
                        for _ in range(request_count)
                    )
                )

        with patch.dict(os.environ, {"PER_REQUEST_CAP_USD": "0.05"}):
            app = create_app(pipeline)
            responses = asyncio.run(send_requests())

        self.assertEqual(len(responses), request_count)
        self.assertTrue(all(response.status_code == 200 for response in responses))
        self.assertEqual(len(pipeline.calls), request_count)

    def test_per_request_cap_clamps_a_larger_client_budget(self) -> None:
        pipeline = FakePipeline()
        with patch.dict(os.environ, {"PER_REQUEST_CAP_USD": "0.03"}):
            app = create_app(pipeline)
            with TestClient(app) as client:
                response = client.post(
                    "/v1/plan",
                    json={
                        "scenario": "A broker plans an API feature for retail clients.",
                        "max_cost_usd": 1.0,
                    },
                )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(pipeline.calls[0][1], 0.03)

    def test_validation_errors_use_the_unified_error_shape(self) -> None:
        with patch.dict(os.environ, {"PER_REQUEST_CAP_USD": "0.05"}):
            app = create_app(FakePipeline())
            with TestClient(app) as client:
                response = client.post(
                    "/v1/plan",
                    json={"scenario": "short", "extra": "not allowed"},
                )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(
            set(response.json()),
            {"error"},
        )
        self.assertEqual(
            set(response.json()["error"]),
            {"type", "message"},
        )
        self.assertEqual(response.json()["error"]["type"], "invalid_request")

    def test_pipeline_errors_map_to_the_documented_statuses(self) -> None:
        for error, status, error_type in (
            (BudgetExceededError("cap reached"), 402, "budget_exceeded"),
            (RateLimitedError("providers rate limited"), 429, "rate_limited"),
            (UpstreamTimeoutError("provider timed out"), 504, "upstream_timeout"),
            (
                ConfigurationError("Model provider configuration is invalid"),
                503,
                "service_unavailable",
            ),
        ):
            pipeline = FakePipeline()
            pipeline.error = error
            with patch.dict(os.environ, {"PER_REQUEST_CAP_USD": "0.05"}):
                app = create_app(pipeline)
                with TestClient(app) as client:
                    response = client.post(
                        "/v1/plan",
                        json={"scenario": "A broker plans an API feature for clients."},
                    )

            self.assertEqual(response.status_code, status)
            self.assertEqual(response.json()["error"]["type"], error_type)

    def test_api_error_reports_request_cost_without_changing_error_body(self) -> None:
        error = UpstreamTimeoutError("provider timed out")
        error.request_cost_usd = 0.012345678
        pipeline = FakePipeline()
        pipeline.error = error
        with patch.dict(os.environ, {"PER_REQUEST_CAP_USD": "0.05"}):
            app = create_app(pipeline)
            with TestClient(app) as client:
                response = client.post(
                    "/v1/plan",
                    json={"scenario": "A broker plans an API feature for clients."},
                )

        self.assertEqual(response.status_code, 504)
        self.assertEqual(
            response.json(),
            {"error": {"type": "upstream_timeout", "message": "provider timed out"}},
        )
        self.assertEqual(response.headers["x-request-cost-usd"], "0.01234568")

    def test_api_reports_cost_for_pipeline_output_errors(self) -> None:
        error = PipelineError("invalid pipeline output")
        error.request_cost_usd = 0.003
        pipeline = FakePipeline()
        pipeline.error = error
        with patch.dict(os.environ, {"PER_REQUEST_CAP_USD": "0.05"}):
            app = create_app(pipeline)
            with TestClient(app) as client:
                response = client.post(
                    "/v1/plan",
                    json={"scenario": "A broker plans an API feature for clients."},
                )

        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.headers["x-request-cost-usd"], "0.00300000")


if __name__ == "__main__":
    unittest.main()
