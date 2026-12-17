from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nubra_client import (
    AsyncPlannerClient,
    BudgetExceededError,
    InvalidRequestError,
    InvalidResponseError,
    PlanResponse,
    PlannerClient,
    RateLimitedError,
    TransportError,
    UpstreamTimeoutError,
)


def plan_payload() -> dict[str, object]:
    return {
        "plan": [
            {
                "step": "Enable a client-specific API key.",
                "why": "The broker must identify the user.",
                "citations": [
                    {
                        "document": "rules.pdf",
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
            "latency_ms": 15,
            "models": [{"step": "understand", "model": "test-model"}],
        },
    }


class PlannerClientTests(unittest.TestCase):
    def test_sync_client_returns_typed_response_and_sends_budget(self) -> None:
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200, json=plan_payload())

        with PlannerClient(
            "https://planner.test",
            transport=httpx.MockTransport(handler),
        ) as client:
            response = client.plan(
                "  A broker wants API access for retail clients.  ",
                max_cost_usd=0.02,
            )

        self.assertIsInstance(response, PlanResponse)
        self.assertEqual(response.plan[0].citations[0].page, 3)
        self.assertEqual(response.usage.cost_usd, 0.001)
        self.assertEqual(
            captured[0].read(),
            b'{"scenario":"A broker wants API access for retail clients.","max_cost_usd":0.02}',
        )

    def test_sync_client_retries_transient_status_with_backoff(self) -> None:
        calls = 0

        def handler(_: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                return httpx.Response(
                    503,
                    headers={"Retry-After": "0"},
                    json={"error": {"type": "service_unavailable", "message": "Retry"}},
                )
            return httpx.Response(200, json=plan_payload())

        with patch("nubra_client.client.time.sleep") as sleep:
            with PlannerClient(
                "https://planner.test",
                max_retries=2,
                transport=httpx.MockTransport(handler),
            ) as client:
                response = client.plan("A broker wants API access for retail clients.")

        self.assertIsInstance(response, PlanResponse)
        self.assertEqual(calls, 2)
        sleep.assert_called_once_with(0.0)

    def test_budget_and_validation_errors_are_typed_and_not_retried(self) -> None:
        for status, error_type, exception in (
            (402, "budget_exceeded", BudgetExceededError),
            (422, "invalid_request", InvalidRequestError),
        ):
            calls = 0

            def handler(_: httpx.Request) -> httpx.Response:
                nonlocal calls
                calls += 1
                return httpx.Response(
                    status,
                    json={"error": {"type": error_type, "message": "Rejected"}},
                )

            with PlannerClient(
                "https://planner.test",
                max_retries=3,
                transport=httpx.MockTransport(handler),
            ) as client:
                with self.assertRaises(exception) as raised:
                    client.plan("A broker wants API access for retail clients.")
            self.assertEqual(calls, 1)
            self.assertEqual(raised.exception.status_code, status)

    def test_timeout_status_and_transport_failure_are_typed(self) -> None:
        timeout_client = PlannerClient(
            "https://planner.test",
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    504,
                    json={"error": {"type": "upstream_timeout", "message": "Timed out"}},
                )
            ),
        )
        with patch("nubra_client.client.time.sleep"):
            with timeout_client:
                with self.assertRaises(UpstreamTimeoutError):
                    timeout_client.plan("A broker wants API access for retail clients.")

        calls = 0

        def timed_out(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            raise httpx.ReadTimeout("Timed out", request=request)

        with patch("nubra_client.client.time.sleep"):
            with PlannerClient(
                "https://planner.test",
                max_retries=3,
                transport=httpx.MockTransport(timed_out),
            ) as client:
                with self.assertRaises(TransportError):
                    client.plan("A broker wants API access for retail clients.")
        self.assertEqual(calls, 4)

    def test_sync_client_recovers_from_transient_transport_timeout(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise httpx.ReadTimeout("Timed out", request=request)
            return httpx.Response(200, json=plan_payload())

        with patch("nubra_client.client.time.sleep") as sleep:
            with PlannerClient(
                "https://planner.test",
                max_retries=1,
                transport=httpx.MockTransport(handler),
            ) as client:
                response = client.plan("A broker wants API access for retail clients.")

        self.assertIsInstance(response, PlanResponse)
        self.assertEqual(calls, 2)
        sleep.assert_called_once_with(0.25)

    def test_success_response_must_match_typed_schema(self) -> None:
        with PlannerClient(
            "https://planner.test",
            transport=httpx.MockTransport(
                lambda _: httpx.Response(200, json={"plan": []})
            ),
        ) as client:
            with self.assertRaises(InvalidResponseError):
                client.plan("A broker wants API access for retail clients.")

    def test_invalid_scenario_is_rejected_before_network_request(self) -> None:
        calls = 0

        def handler(_: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(200, json=plan_payload())

        with PlannerClient(
            "https://planner.test",
            transport=httpx.MockTransport(handler),
        ) as client:
            with self.assertRaises(ValueError):
                client.plan("  too short ")
        self.assertEqual(calls, 0)


class AsyncPlannerClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_async_client_retries_transient_status_and_returns_typed_response(self) -> None:
        calls = 0

        def handler(_: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                return httpx.Response(
                    502,
                    json={"error": {"type": "upstream_error", "message": "Retry"}},
                )
            return httpx.Response(200, json=plan_payload())

        sleep = AsyncMock()
        with patch("nubra_client.client.asyncio.sleep", new=sleep):
            async with AsyncPlannerClient(
                "https://planner.test",
                max_retries=1,
                retry_backoff_seconds=0.1,
                transport=httpx.MockTransport(handler),
            ) as client:
                response = await client.plan(
                    "A broker wants API access for retail clients."
                )

        self.assertIsInstance(response, PlanResponse)
        self.assertEqual(calls, 2)
        sleep.assert_awaited_once_with(0.1)

    async def test_async_client_retries_transient_transport_timeout(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise httpx.ReadTimeout("Timed out", request=request)
            return httpx.Response(200, json=plan_payload())

        sleep = AsyncMock()
        with patch("nubra_client.client.asyncio.sleep", new=sleep):
            async with AsyncPlannerClient(
                "https://planner.test",
                max_retries=1,
                retry_backoff_seconds=0.1,
                transport=httpx.MockTransport(handler),
            ) as client:
                response = await client.plan(
                    "A broker wants API access for retail clients."
                )

        self.assertIsInstance(response, PlanResponse)
        self.assertEqual(calls, 2)
        sleep.assert_awaited_once_with(0.1)


if __name__ == "__main__":
    unittest.main()
