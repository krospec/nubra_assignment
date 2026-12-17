from __future__ import annotations

import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import yaml

from llm.gateway import (
    apply_selected_routes,
    BudgetExceededError,
    ConfigurationError,
    CostMeter,
    LLMGateway,
    TokenBucket,
    load_config,
)


def model_config(
    provider: str = "openai_compatible",
    *,
    api_key_env: str | None = None,
) -> dict[str, Any]:
    return {
        "provider": provider,
        "base_url": "https://provider.test/v1",
        "model": "test-model",
        "api_key_env": api_key_env,
        "rpm": 600,
        "tpm": 10000,
        "timeout_seconds": 2,
        "input_cost_per_million_usd": 1000,
        "output_cost_per_million_usd": 2000,
    }


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, duration: float) -> None:
        self.now += duration


class GatewayTests(unittest.TestCase):
    def make_config(
        self,
        models: dict[str, dict[str, Any]],
        routes: dict[str, list[str]],
        *,
        retries: int = 1,
        budget: float = 2.0,
    ) -> tuple[tempfile.TemporaryDirectory[str], Path]:
        directory = tempfile.TemporaryDirectory()
        path = Path(directory.name) / "models.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "defaults": {
                        "budget_usd": budget,
                        "retries": retries,
                        "backoff_seconds": 0.1,
                        "max_backoff_seconds": 1.0,
                    },
                    "models": models,
                    "routes": routes,
                }
            ),
            encoding="utf-8",
        )
        return directory, path

    def test_configured_gemini_and_groq_models_use_expected_routes_and_keys(self) -> None:
        config = load_config(Path(__file__).resolve().parents[2] / "config" / "models.yaml")

        gemini = config.models["gemini-flash-lite"]
        groq = config.models["groq-gpt-oss-20b"]
        self.assertEqual(gemini.api_key_env, "GEMINI_API_KEY")
        self.assertEqual(
            gemini.base_url,
            "https://generativelanguage.googleapis.com/v1beta/openai",
        )
        self.assertEqual(gemini.model, "gemini-3.5-flash-lite")
        self.assertEqual(groq.api_key_env, "GROQ_API_KEY")
        self.assertEqual(groq.base_url, "https://api.groq.com/openai/v1")
        self.assertEqual(groq.model, "openai/gpt-oss-20b")
        self.assertEqual(groq.max_output_tokens_parameter, "max_completion_tokens")
        self.assertEqual(groq.reasoning_effort, "low")
        self.assertEqual(groq.reasoning_format, "hidden")
        self.assertEqual(set(config.models), {"gemini-flash-lite", "groq-gpt-oss-20b"})
        self.assertEqual(
            config.routes,
            {
                "understand": ["gemini-flash-lite", "groq-gpt-oss-20b"],
                "draft": ["gemini-flash-lite", "groq-gpt-oss-20b"],
                "verify": ["gemini-flash-lite", "groq-gpt-oss-20b"],
            },
        )

    @staticmethod
    def openai_response() -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ready"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    def test_selected_model_routes_override_primary_and_keep_configured_fallbacks(self) -> None:
        directory, config_path = self.make_config(
            {
                "first": model_config(),
                "second": model_config(),
                "third": model_config(),
            },
            {
                "understand": ["first", "second", "third"],
                "draft": ["first", "second", "third"],
                "verify": ["first", "second", "third"],
            },
        )
        selected_path = Path(directory.name) / "selected.yaml"
        selected_path.write_text(
            yaml.safe_dump(
                {
                    "steps": {
                        "understand": "second",
                        "draft": "third",
                        "verify": "first",
                    },
                    "fallbacks": {
                        "understand": ["first"],
                        "draft": ["second"],
                        "verify": ["third"],
                    },
                }
            ),
            encoding="utf-8",
        )
        config = load_config(config_path)

        apply_selected_routes(config, selected_path)

        self.assertEqual(config.routes["understand"], ["second", "first", "third"])
        self.assertEqual(config.routes["draft"], ["third", "second", "first"])
        self.assertEqual(config.routes["verify"], ["first", "third", "second"])
        directory.cleanup()

    def test_selected_model_routes_reject_unknown_models(self) -> None:
        directory, config_path = self.make_config(
            {"first": model_config()},
            {
                "understand": ["first"],
                "draft": ["first"],
                "verify": ["first"],
            },
        )
        selected_path = Path(directory.name) / "selected.yaml"
        selected_path.write_text(
            yaml.safe_dump(
                {
                    "steps": {
                        "understand": "missing",
                        "draft": "first",
                        "verify": "first",
                    },
                    "fallbacks": {
                        "understand": [],
                        "draft": [],
                        "verify": [],
                    },
                }
            ),
            encoding="utf-8",
        )
        config = load_config(config_path)

        with self.assertRaises(ConfigurationError):
            apply_selected_routes(config, selected_path)
        directory.cleanup()

    def test_openai_compatible_request_is_metered_from_reported_usage(self) -> None:
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return self.openai_response()

        local_model = model_config()
        local_model.update(
            {
                "max_output_tokens_parameter": "max_completion_tokens",
                "reasoning_effort": "low",
                "reasoning_format": "hidden",
            }
        )
        directory, config_path = self.make_config(
            {"local": local_model},
            {"understand": ["local"]},
        )
        with directory, LLMGateway(
            config_path,
            transport=httpx.MockTransport(handler),
            sleep=lambda _: None,
        ) as gateway:
            result = gateway.complete(
                "understand",
                [
                    {"role": "system", "content": "system prompt"},
                    {"role": "user", "content": "question"},
                ],
                max_tokens=8,
            )

        self.assertEqual(captured[0].url.path, "/v1/chat/completions")
        payload = yaml.safe_load(captured[0].content)
        self.assertEqual(payload["max_completion_tokens"], 8)
        self.assertNotIn("max_tokens", payload)
        self.assertEqual(payload["reasoning_effort"], "low")
        self.assertEqual(payload["reasoning_format"], "hidden")
        self.assertEqual(result.text, "ready")
        self.assertEqual(result.input_tokens, 10)
        self.assertEqual(result.output_tokens, 5)
        self.assertAlmostEqual(result.cost_usd, 0.02)
        self.assertAlmostEqual(gateway.cost_meter.spent_usd, 0.02)
        self.assertEqual(gateway.cost_meter.reserved_usd, 0)

    def test_anthropic_request_separates_system_prompt_and_adds_key(self) -> None:
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(
                200,
                json={
                    "content": [{"type": "text", "text": "draft"}],
                    "usage": {"input_tokens": 11, "output_tokens": 7},
                },
            )

        directory, config_path = self.make_config(
            {"claude": model_config("anthropic", api_key_env="TEST_ANTHROPIC_KEY")},
            {"draft": ["claude"]},
        )
        with directory, patch.dict(os.environ, {"TEST_ANTHROPIC_KEY": "secret"}):
            with LLMGateway(
                config_path,
                transport=httpx.MockTransport(handler),
                sleep=lambda _: None,
            ) as gateway:
                result = gateway.complete(
                    "draft",
                    [
                        {"role": "system", "content": "follow policy"},
                        {"role": "user", "content": "draft this"},
                    ],
                    max_tokens=8,
                )

        import json

        payload = json.loads(captured[0].content)
        self.assertEqual(captured[0].url.path, "/v1/messages")
        self.assertEqual(captured[0].headers["x-api-key"], "secret")
        self.assertEqual(payload["system"], "follow policy")
        self.assertEqual(payload["messages"], [{"role": "user", "content": "draft this"}])
        self.assertEqual(result.text, "draft")

    def test_missing_api_key_fails_and_releases_budget_reservation(self) -> None:
        directory, config_path = self.make_config(
            {"claude": model_config("anthropic", api_key_env="TEST_ANTHROPIC_KEY")},
            {"draft": ["claude"]},
        )
        with directory, patch.dict(os.environ, {"TEST_ANTHROPIC_KEY": ""}):
            with LLMGateway(
                config_path,
                transport=httpx.MockTransport(lambda _: self.openai_response()),
                sleep=lambda _: None,
            ) as gateway:
                with self.assertRaisesRegex(ConfigurationError, "TEST_ANTHROPIC_KEY"):
                    gateway.complete(
                        "draft",
                        [{"role": "user", "content": "draft this"}],
                        max_tokens=8,
                    )
                self.assertEqual(gateway.cost_meter.reserved_usd, 0)

    def test_request_budget_is_reserved_before_a_provider_call(self) -> None:
        calls = 0

        def handler(_: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return self.openai_response()

        directory, config_path = self.make_config(
            {"local": model_config()},
            {"understand": ["local"]},
        )
        with directory, LLMGateway(
            config_path,
            transport=httpx.MockTransport(handler),
            sleep=lambda _: None,
        ) as gateway:
            request_meter = CostMeter(0.001)
            with self.assertRaises(BudgetExceededError):
                gateway.complete(
                    "understand",
                    [{"role": "user", "content": "question"}],
                    max_tokens=8,
                    request_cost_meter=request_meter,
                )

        self.assertEqual(calls, 0)
        self.assertEqual(gateway.cost_meter.reserved_usd, 0)
        self.assertEqual(request_meter.reserved_usd, 0)

    def test_rate_limit_and_server_errors_retry_then_fall_back(self) -> None:
        calls: list[str] = []
        primary_attempts = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal primary_attempts
            model_name = request.url.host
            calls.append(model_name)
            if model_name == "primary.test":
                primary_attempts += 1
                return httpx.Response(429 if primary_attempts == 1 else 503)
            return self.openai_response()

        primary = model_config()
        primary["base_url"] = "https://primary.test/v1"
        fallback = model_config()
        fallback["base_url"] = "https://fallback.test/v1"
        directory, config_path = self.make_config(
            {"primary": primary, "fallback": fallback},
            {"draft": ["primary", "fallback"]},
        )
        with directory, LLMGateway(
            config_path,
            transport=httpx.MockTransport(handler),
            sleep=lambda _: None,
        ) as gateway:
            result = gateway.complete(
                "draft",
                [{"role": "user", "content": "question"}],
                max_tokens=8,
            )

        self.assertEqual(calls, ["primary.test", "primary.test", "fallback.test"])
        self.assertEqual(result.model, "fallback")

    def test_timeout_is_retried(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise httpx.ReadTimeout("timeout", request=request)
            return self.openai_response()

        directory, config_path = self.make_config(
            {"local": model_config()},
            {"verify": ["local"]},
        )
        with directory, LLMGateway(
            config_path,
            transport=httpx.MockTransport(handler),
            sleep=lambda _: None,
        ) as gateway:
            result = gateway.complete(
                "verify",
                [{"role": "user", "content": "check this"}],
                max_tokens=8,
            )

        self.assertEqual(calls, 2)
        self.assertEqual(result.text, "ready")

    def test_token_bucket_refills_at_configured_rate(self) -> None:
        clock = FakeClock()
        bucket = TokenBucket(2, 1, clock=clock, sleep=clock.sleep)

        bucket.acquire(2)
        bucket.acquire(1)

        self.assertAlmostEqual(clock.now, 1.0)

    def test_cost_reservations_are_exact_under_parallel_requests(self) -> None:
        meter = CostMeter(0.25)
        barrier = threading.Barrier(25)

        def charge() -> None:
            barrier.wait()
            reservation = meter.reserve(0.01)
            meter.settle(reservation, 0.01)

        with ThreadPoolExecutor(max_workers=25) as executor:
            list(executor.map(lambda _: charge(), range(25)))

        self.assertAlmostEqual(meter.spent_usd, 0.25)
        self.assertEqual(meter.reserved_usd, 0)
        with self.assertRaises(BudgetExceededError):
            meter.reserve(0.01)


if __name__ == "__main__":
    unittest.main()
