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

    def test_configured_gemini_groq_and_mistral_models_use_expected_routes(self) -> None:
        config = load_config(Path(__file__).resolve().parents[2] / "config" / "models.yaml")

        nvidia = config.models["nvidia-nemotron-3-ultra"]
        gemini = config.models["gemini-flash-lite"]
        groq = config.models["groq-gpt-oss-20b"]
        mistral = config.models["mistral-small"]
        self.assertEqual(nvidia.api_key_env, "NVIDIA_API_KEY")
        self.assertEqual(nvidia.base_url, "https://integrate.api.nvidia.com/v1")
        self.assertEqual(nvidia.model, "nvidia/nemotron-3-ultra-550b-a55b")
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
        self.assertEqual(mistral.api_key_env, "MISTRAL_API_KEY")
        self.assertEqual(mistral.base_url, "https://api.mistral.ai/v1")
        self.assertEqual(mistral.model, "mistral-small-latest")
        self.assertEqual(mistral.input_cost_per_million_usd, 0.15)
        self.assertEqual(config.models["mistral-large"].input_cost_per_million_usd, 0.70)
        self.assertEqual(
            set(config.models),
            {
                "nvidia-nemotron-3-ultra",
                "nvidia-nemotron-3.5-lightning",
                "nvidia-nemotron-3-nano",
                "nvidia-nemotron-3.5-bolt",
                "gemini-flash-lite",
                "groq-gpt-oss-20b",
                "mistral-small",
                "mistral-large",
            },
        )
        self.assertEqual(
            config.routes,
            {
                "understand": [
                    "nvidia-nemotron-3-ultra",
                    "nvidia-nemotron-3.5-lightning",
                    "gemini-flash-lite",
                    "groq-gpt-oss-20b",
                    "mistral-small",
                ],
                "draft": [
                    "nvidia-nemotron-3-ultra",
                    "nvidia-nemotron-3.5-lightning",
                    "gemini-flash-lite",
                    "groq-gpt-oss-20b",
                    "mistral-large",
                ],
                "verify": [
                    "nvidia-nemotron-3-ultra",
                    "nvidia-nemotron-3.5-lightning",
                    "gemini-flash-lite",
                    "groq-gpt-oss-20b",
                    "mistral-small",
                ],
            },
        )

    def test_mistral_openai_compatible_response_with_mocked_provider(self) -> None:
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return self.openai_response()

        config_path = Path(__file__).resolve().parents[2] / "config" / "models.yaml"
        with patch.dict(os.environ, {"MISTRAL_API_KEY": "test-key-not-real"}):
            with LLMGateway(
                config_path,
                transport=httpx.MockTransport(handler),
                sleep=lambda _: None,
            ) as gateway:
                gateway.config.routes["understand"] = ["mistral-small"]
                result = gateway.complete(
                    "understand",
                    [{"role": "user", "content": "test request"}],
                    max_tokens=8,
                )

        self.assertEqual(str(captured[0].url), "https://api.mistral.ai/v1/chat/completions")
        self.assertEqual(captured[0].headers["authorization"], "Bearer test-key-not-real")
        payload = yaml.safe_load(captured[0].content)
        self.assertEqual(payload["model"], "mistral-small-latest")
        self.assertNotIn("temperature", payload)
        self.assertEqual(result.text, "ready")
        self.assertEqual(result.model, "mistral-small")

    def test_assignment_model_list_schema_loads_and_omits_temperature_by_default(self) -> None:
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return self.openai_response()

        directory = tempfile.TemporaryDirectory()
        config_path = Path(directory.name) / "models.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    "defaults": {
                        "budget_usd": 2.0,
                        "retries": 0,
                        "backoff_seconds": 0,
                        "max_backoff_seconds": 1,
                    },
                    "models": [
                        {
                            "id": "small-fast",
                            "api": "openai",
                            "base_url": "https://provider.test/v1",
                            "api_key_env": None,
                            "model": "provider-model",
                            "price_per_million_tokens": {"input": 0.15, "output": 0.60},
                            "limits": {
                                "requests_per_minute": 60,
                                "tokens_per_minute": 100000,
                            },
                        }
                    ],
                    "routes": {"understand": ["small-fast"]},
                }
            ),
            encoding="utf-8",
        )
        with directory, LLMGateway(
            config_path,
            transport=httpx.MockTransport(handler),
            sleep=lambda _: None,
        ) as gateway:
            result = gateway.complete(
                "understand",
                [{"role": "user", "content": "test request"}],
                max_tokens=8,
            )

        payload = yaml.safe_load(captured[0].content)
        self.assertEqual(result.model, "small-fast")
        self.assertNotIn("temperature", payload)
        self.assertEqual(gateway.config.models["small-fast"].rpm, 60)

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
                    "passed": True,
                    "selection_status": "passed",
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

    def test_selected_model_routes_ignore_unknown_models(self) -> None:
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
                    "passed": True,
                    "selection_status": "passed",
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

        configured_routes = {step: route.copy() for step, route in config.routes.items()}
        apply_selected_routes(config, selected_path)
        self.assertEqual(config.routes, configured_routes)
        directory.cleanup()

    def test_unvalidated_selected_routes_are_ignored(self) -> None:
        directory, config_path = self.make_config(
            {"first": model_config(), "second": model_config()},
            {
                "understand": ["first", "second"],
                "draft": ["first", "second"],
                "verify": ["first", "second"],
            },
        )
        selected_path = Path(directory.name) / "selected.yaml"
        selected_path.write_text(
            yaml.safe_dump(
                {
                    "passed": False,
                    "selection_status": "pending_optimizer",
                    "steps": {
                        "understand": "second",
                        "draft": "second",
                        "verify": "second",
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
        configured_routes = {step: route.copy() for step, route in config.routes.items()}

        apply_selected_routes(config, selected_path)

        self.assertEqual(config.routes, configured_routes)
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
                if primary_attempts == 1:
                    return httpx.Response(429, headers={"retry-after": "1"})
                return httpx.Response(503)
            return self.openai_response()

        primary = model_config()
        primary["base_url"] = "https://primary.test/v1"
        fallback = model_config()
        fallback["base_url"] = "https://fallback.test/v1"
        directory, config_path = self.make_config(
            {"primary": primary, "fallback": fallback},
            {"draft": ["primary", "fallback"]},
        )
        delays: list[float] = []
        with directory, patch("llm.gateway.random.uniform", return_value=0.1):
            with LLMGateway(
                config_path,
                transport=httpx.MockTransport(handler),
                sleep=delays.append,
            ) as gateway:
                result = gateway.complete(
                    "draft",
                    [{"role": "user", "content": "question"}],
                    max_tokens=8,
                )

        self.assertEqual(calls, ["primary.test", "primary.test", "fallback.test"])
        self.assertEqual(result.model, "fallback")
        self.assertEqual(delays, [1.1])

    def test_request_larger_than_primary_tpm_capacity_uses_fallback(self) -> None:
        calls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request.url.host)
            return self.openai_response()

        primary = model_config()
        primary["base_url"] = "https://primary.test/v1"
        primary["tpm"] = 20
        fallback = model_config()
        fallback["base_url"] = "https://fallback.test/v1"
        directory, config_path = self.make_config(
            {"primary": primary, "fallback": fallback},
            {"understand": ["primary", "fallback"]},
        )
        with directory, LLMGateway(
            config_path,
            transport=httpx.MockTransport(handler),
            sleep=lambda _: None,
        ) as gateway:
            result = gateway.complete(
                "understand",
                [{"role": "user", "content": "question"}],
                max_tokens=8,
            )

        self.assertEqual(calls, ["fallback.test"])
        self.assertEqual(result.model, "fallback")

    def test_success_refunds_unused_tpm_reservation(self) -> None:
        clock = FakeClock()
        local = model_config()
        local["tpm"] = 25
        directory, config_path = self.make_config(
            {"local": local},
            {"understand": ["local"]},
        )
        with directory, LLMGateway(
            config_path,
            transport=httpx.MockTransport(lambda _: self.openai_response()),
            sleep=clock.sleep,
            clock=clock,
        ) as gateway:
            for _ in range(2):
                gateway.complete(
                    "understand",
                    [{"role": "user", "content": "x"}],
                    max_tokens=8,
                )

        self.assertAlmostEqual(clock.now, 36.0)

    def test_empty_provider_response_falls_back_and_counts_estimated_spend(self) -> None:
        calls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request.url.host)
            if request.url.host == "primary.test":
                return httpx.Response(
                    200,
                    json={
                        "choices": [{"message": {"content": ""}}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 0},
                    },
                )
            return self.openai_response()

        primary = model_config()
        primary["base_url"] = "https://primary.test/v1"
        fallback = model_config()
        fallback["base_url"] = "https://fallback.test/v1"
        directory, config_path = self.make_config(
            {"primary": primary, "fallback": fallback},
            {"draft": ["primary", "fallback"]},
            retries=2,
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
            spent = gateway.cost_meter.spent_usd

        self.assertEqual(calls, ["primary.test", "fallback.test"])
        self.assertEqual(result.model, "fallback")
        self.assertGreater(spent, result.cost_usd)

    def test_timeout_falls_back_without_retrying_the_hung_model(self) -> None:
        calls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request.url.host)
            if request.url.host == "primary.test":
                raise httpx.ReadTimeout("timeout", request=request)
            return self.openai_response()

        primary = model_config()
        primary["base_url"] = "https://primary.test/v1"
        fallback = model_config()
        fallback["base_url"] = "https://fallback.test/v1"
        directory, config_path = self.make_config(
            {"primary": primary, "fallback": fallback},
            {"verify": ["primary", "fallback"]},
        )
        delays: list[float] = []
        with directory, LLMGateway(
            config_path,
            transport=httpx.MockTransport(handler),
            sleep=delays.append,
        ) as gateway:
            result = gateway.complete(
                "verify",
                [{"role": "user", "content": "check this"}],
                max_tokens=8,
            )

        self.assertEqual(calls, ["primary.test", "fallback.test"])
        self.assertEqual(delays, [])
        self.assertEqual(result.text, "ready")
        self.assertGreater(gateway.cost_meter.spent_usd, result.cost_usd)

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

    def test_gateway_completes_25_parallel_requests_with_exact_budget_totals(self) -> None:
        request_count = 25
        barrier = threading.Barrier(request_count)
        active_lock = threading.Lock()
        active_requests = 0
        max_active_requests = 0

        def handler(_: httpx.Request) -> httpx.Response:
            nonlocal active_requests, max_active_requests
            with active_lock:
                active_requests += 1
                max_active_requests = max(max_active_requests, active_requests)
            barrier.wait(timeout=10)
            with active_lock:
                active_requests -= 1
            return self.openai_response()

        local = model_config()
        local.update(
            {
                "rpm": 25,
                "tpm": 2000,
                "input_cost_per_million_usd": 1,
                "output_cost_per_million_usd": 2,
            }
        )
        directory, config_path = self.make_config(
            {"local": local},
            {"understand": ["local"]},
            budget=0.001,
        )

        def make_request(_: int) -> tuple[float, CostMeter]:
            request_meter = CostMeter(0.0001)
            result = gateway.complete(
                "understand",
                [{"role": "user", "content": "question"}],
                max_tokens=8,
                request_cost_meter=request_meter,
            )
            return result.cost_usd, request_meter

        with directory, LLMGateway(
            config_path,
            transport=httpx.MockTransport(handler),
            sleep=lambda _: None,
        ) as gateway:
            with ThreadPoolExecutor(max_workers=request_count) as executor:
                results = list(executor.map(make_request, range(request_count)))

        self.assertEqual(len(results), request_count)
        self.assertEqual(max_active_requests, request_count)
        self.assertTrue(all(cost == 0.00002 for cost, _ in results))
        self.assertTrue(
            all(meter.spent_usd == 0.00002 and meter.reserved_usd == 0 for _, meter in results)
        )
        self.assertAlmostEqual(gateway.cost_meter.spent_usd, 0.0005)
        self.assertEqual(gateway.cost_meter.reserved_usd, 0)


if __name__ == "__main__":
    unittest.main()
