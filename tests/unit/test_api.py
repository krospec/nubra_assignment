from __future__ import annotations

import os
import unittest
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.main import create_app
from llm.gateway import (
    BudgetExceededError,
    ConfigurationError,
    RateLimitedError,
    UpstreamTimeoutError,
)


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


class APITests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
