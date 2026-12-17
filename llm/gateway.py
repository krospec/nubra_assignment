from __future__ import annotations

import math
import os
import threading
import time
import uuid
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import httpx
import yaml


class GatewayError(RuntimeError):
    pass


class ConfigurationError(GatewayError):
    pass


class BudgetExceededError(GatewayError):
    pass


class ProviderError(GatewayError):
    pass


class RetryableProviderError(ProviderError):
    pass


class RateLimitedError(RetryableProviderError):
    pass


class UpstreamTimeoutError(RetryableProviderError):
    pass


@dataclass(frozen=True)
class ModelConfig:
    name: str
    provider: str
    base_url: str
    model: str
    api_key_env: str | None
    rpm: float
    tpm: float
    timeout_seconds: float
    input_cost_per_million_usd: float
    output_cost_per_million_usd: float
    max_output_tokens_parameter: str = "max_tokens"
    reasoning_effort: str | None = None
    reasoning_format: str | None = None


@dataclass(frozen=True)
class GatewayConfig:
    models: dict[str, ModelConfig]
    routes: dict[str, list[str]]
    budget_usd: float
    retries: int
    backoff_seconds: float
    max_backoff_seconds: float


@dataclass(frozen=True)
class Completion:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float


def _positive_number(value: Any, name: str, *, allow_zero: bool = False) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ConfigurationError(f"{name} must be a number") from error
    if not math.isfinite(number) or number < 0 or (number == 0 and not allow_zero):
        requirement = "non-negative" if allow_zero else "greater than zero"
        raise ConfigurationError(f"{name} must be {requirement}")
    return number


def load_config(path: Path) -> GatewayConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ConfigurationError("Model configuration must be a YAML mapping")

    defaults = raw.get("defaults")
    models_raw = raw.get("models")
    routes_raw = raw.get("routes")
    if not isinstance(defaults, dict) or not isinstance(models_raw, dict):
        raise ConfigurationError("Configuration requires defaults and models mappings")
    if not isinstance(routes_raw, dict):
        raise ConfigurationError("Configuration requires a routes mapping")

    models: dict[str, ModelConfig] = {}
    for name, value in models_raw.items():
        if not isinstance(value, dict):
            raise ConfigurationError(f"Model {name} must be a mapping")
        provider = value.get("provider")
        if provider not in {"openai_compatible", "anthropic"}:
            raise ConfigurationError(f"Unsupported provider for model {name}: {provider}")
        api_key_env = value.get("api_key_env")
        if api_key_env is not None and not isinstance(api_key_env, str):
            raise ConfigurationError(f"api_key_env for model {name} must be a string or null")
        if provider == "anthropic" and not api_key_env:
            raise ConfigurationError(f"Anthropic model {name} requires api_key_env")
        max_output_tokens_parameter = value.get(
            "max_output_tokens_parameter", "max_tokens"
        )
        if max_output_tokens_parameter not in {"max_tokens", "max_completion_tokens"}:
            raise ConfigurationError(
                f"{name}.max_output_tokens_parameter must be max_tokens "
                "or max_completion_tokens"
            )
        reasoning_effort = value.get("reasoning_effort")
        if reasoning_effort is not None and reasoning_effort not in {
            "low",
            "medium",
            "high",
        }:
            raise ConfigurationError(
                f"{name}.reasoning_effort must be low, medium, high, or omitted"
            )
        reasoning_format = value.get("reasoning_format")
        if reasoning_format is not None and reasoning_format not in {
            "parsed",
            "raw",
            "hidden",
        }:
            raise ConfigurationError(
                f"{name}.reasoning_format must be parsed, raw, hidden, or omitted"
            )
        if provider == "anthropic" and (
            max_output_tokens_parameter != "max_tokens"
            or reasoning_effort is not None
            or reasoning_format is not None
        ):
            raise ConfigurationError(
                f"{name} uses Anthropic; OpenAI-compatible request options are not supported"
            )

        base_url = value.get("base_url")
        model_id = value.get("model")
        if not isinstance(base_url, str) or not base_url.startswith(("http://", "https://")):
            raise ConfigurationError(f"Model {name} requires an HTTP(S) base_url")
        if not isinstance(model_id, str) or not model_id.strip():
            raise ConfigurationError(f"Model {name} requires a model identifier")
        models[name] = ModelConfig(
            name=name,
            provider=provider,
            base_url=base_url.rstrip("/"),
            model=model_id,
            api_key_env=api_key_env,
            rpm=_positive_number(value.get("rpm"), f"{name}.rpm"),
            tpm=_positive_number(value.get("tpm"), f"{name}.tpm"),
            timeout_seconds=_positive_number(
                value.get("timeout_seconds"), f"{name}.timeout_seconds"
            ),
            input_cost_per_million_usd=_positive_number(
                value.get("input_cost_per_million_usd"),
                f"{name}.input_cost_per_million_usd",
                allow_zero=True,
            ),
            output_cost_per_million_usd=_positive_number(
                value.get("output_cost_per_million_usd"),
                f"{name}.output_cost_per_million_usd",
                allow_zero=True,
            ),
            max_output_tokens_parameter=max_output_tokens_parameter,
            reasoning_effort=reasoning_effort,
            reasoning_format=reasoning_format,
        )

    routes: dict[str, list[str]] = {}
    for step, value in routes_raw.items():
        if not isinstance(value, list) or not value:
            raise ConfigurationError(f"Route {step} must contain at least one model")
        if any(model_name not in models for model_name in value):
            raise ConfigurationError(f"Route {step} references an unknown model")
        routes[step] = value

    retries = defaults.get("retries")
    if not isinstance(retries, int) or retries < 0:
        raise ConfigurationError("defaults.retries must be a non-negative integer")
    return GatewayConfig(
        models=models,
        routes=routes,
        budget_usd=_positive_number(
            defaults.get("budget_usd"), "defaults.budget_usd", allow_zero=True
        ),
        retries=retries,
        backoff_seconds=_positive_number(
            defaults.get("backoff_seconds"), "defaults.backoff_seconds", allow_zero=True
        ),
        max_backoff_seconds=_positive_number(
            defaults.get("max_backoff_seconds"), "defaults.max_backoff_seconds"
        ),
    )


def apply_selected_routes(config: GatewayConfig, path: Path) -> None:
    if not path.exists():
        return
    try:
        selected = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ConfigurationError("Selected model configuration is invalid YAML") from error
    if not isinstance(selected, dict):
        raise ConfigurationError("Selected model configuration must be a YAML mapping")
    steps = selected.get("steps")
    fallbacks = selected.get("fallbacks")
    if not isinstance(steps, dict) or not isinstance(fallbacks, dict):
        raise ConfigurationError("Selected model configuration requires steps and fallbacks")
    if set(steps) != set(config.routes) or set(fallbacks) != set(config.routes):
        raise ConfigurationError("Selected model configuration must cover every model route")

    updated_routes: dict[str, list[str]] = {}
    for step, configured_route in config.routes.items():
        primary = steps[step]
        fallback_models = fallbacks[step]
        if not isinstance(primary, str) or not isinstance(fallback_models, list):
            raise ConfigurationError(f"Selected model route {step} is malformed")
        if any(not isinstance(model, str) for model in fallback_models):
            raise ConfigurationError(f"Selected model fallbacks for {step} must be strings")
        requested = [primary, *fallback_models]
        if len(set(requested)) != len(requested):
            raise ConfigurationError(f"Selected model route {step} contains duplicates")
        if any(model not in configured_route for model in requested):
            raise ConfigurationError(
                f"Selected model route {step} references a model not configured in models.yaml"
            )
        updated_routes[step] = [
            *requested,
            *(model for model in configured_route if model not in requested),
        ]
    config.routes.update(updated_routes)


class TokenBucket:
    def __init__(
        self,
        capacity: float,
        refill_per_second: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if capacity <= 0 or refill_per_second <= 0:
            raise ValueError("Token-bucket capacity and refill rate must be positive")
        self.capacity = capacity
        self.refill_per_second = refill_per_second
        self._tokens = capacity
        self._updated_at = clock()
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()

    def acquire(self, amount: float = 1.0) -> None:
        if amount < 0:
            raise ValueError("Token amount must not be negative")
        if amount > self.capacity:
            raise ValueError(
                f"Request needs {amount:g} tokens, above bucket capacity {self.capacity:g}"
            )
        while amount:
            with self._lock:
                now = self._clock()
                elapsed = max(0.0, now - self._updated_at)
                self._tokens = min(
                    self.capacity,
                    self._tokens + elapsed * self.refill_per_second,
                )
                self._updated_at = now
                if self._tokens >= amount:
                    self._tokens -= amount
                    return
                wait_seconds = (amount - self._tokens) / self.refill_per_second
            self._sleep(wait_seconds)


class ModelRateLimiter:
    def __init__(
        self,
        rpm: float,
        tpm: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.requests = TokenBucket(rpm, rpm / 60.0, clock=clock, sleep=sleep)
        self.tokens = TokenBucket(tpm, tpm / 60.0, clock=clock, sleep=sleep)

    def acquire(self, estimated_tokens: int) -> None:
        if estimated_tokens > self.tokens.capacity:
            raise ValueError(
                f"Request estimates {estimated_tokens} tokens, above TPM capacity "
                f"{self.tokens.capacity:g}"
            )
        self.requests.acquire()
        self.tokens.acquire(estimated_tokens)


class CostMeter:
    def __init__(self, budget_usd: float) -> None:
        if not math.isfinite(budget_usd) or budget_usd < 0:
            raise ValueError("Budget must be a finite non-negative amount")
        self.budget_usd = Decimal(str(budget_usd))
        self._spent_usd = Decimal("0")
        self._reservations: dict[str, Decimal] = {}
        self._lock = threading.Lock()

    @property
    def spent_usd(self) -> float:
        with self._lock:
            return float(self._spent_usd)

    @property
    def reserved_usd(self) -> float:
        with self._lock:
            return float(sum(self._reservations.values(), Decimal("0")))

    def reserve(self, amount_usd: float) -> str:
        if not math.isfinite(amount_usd) or amount_usd < 0:
            raise ValueError("Reservation must be a finite non-negative amount")
        amount = Decimal(str(amount_usd))
        with self._lock:
            total_reserved = sum(self._reservations.values(), Decimal("0"))
            if self._spent_usd + total_reserved + amount > self.budget_usd:
                raise BudgetExceededError("Request would exceed the configured LLM budget")
            reservation_id = uuid.uuid4().hex
            self._reservations[reservation_id] = amount
            return reservation_id

    def settle(self, reservation_id: str, actual_cost_usd: float) -> None:
        if not math.isfinite(actual_cost_usd) or actual_cost_usd < 0:
            raise ValueError("Actual cost must be a finite non-negative amount")
        actual_cost = Decimal(str(actual_cost_usd))
        with self._lock:
            if reservation_id not in self._reservations:
                raise KeyError("Unknown or already settled cost reservation")
            del self._reservations[reservation_id]
            self._spent_usd += actual_cost
            if self._spent_usd + sum(
                self._reservations.values(), Decimal("0")
            ) > self.budget_usd:
                raise BudgetExceededError("Settled usage exceeded the configured LLM budget")

    def cancel(self, reservation_id: str) -> None:
        with self._lock:
            if reservation_id not in self._reservations:
                raise KeyError("Unknown or already settled cost reservation")
            del self._reservations[reservation_id]


class LLMGateway:
    def __init__(
        self,
        config_path: Path,
        *,
        total_budget_usd: float | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = load_config(config_path)
        self.cost_meter = CostMeter(
            self.config.budget_usd if total_budget_usd is None else total_budget_usd
        )
        self._sleep = sleep
        self._client = httpx.Client(transport=transport)
        self._limiters = {
            name: ModelRateLimiter(
                model.rpm, model.tpm, clock=clock, sleep=sleep
            )
            for name, model in self.config.models.items()
        }

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> LLMGateway:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @staticmethod
    def _estimated_tokens(messages: Sequence[Mapping[str, str]], max_tokens: int) -> int:
        # UTF-8 bytes conservatively bound normal byte-fallback tokenizers.
        prompt_ceiling = sum(
            len(str(message.get("content", "")).encode("utf-8")) + 16
            for message in messages
        )
        return prompt_ceiling + max_tokens

    @staticmethod
    def _cost(model: ModelConfig, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens * model.input_cost_per_million_usd
            + output_tokens * model.output_cost_per_million_usd
        ) / 1_000_000.0

    def complete(
        self,
        step: str,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        request_cost_meter: CostMeter | None = None,
    ) -> Completion:
        if not messages or max_tokens <= 0:
            raise ValueError("Messages and a positive max_tokens value are required")
        for message in messages:
            if message.get("role") not in {"system", "user", "assistant"}:
                raise ValueError("Message roles must be system, user, or assistant")
            if not isinstance(message.get("content"), str):
                raise ValueError("Each message must contain string content")
        if not math.isfinite(temperature) or not 0 <= temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")

        model_names = self.config.routes.get(step)
        if not model_names:
            raise ConfigurationError(f"No model route configured for step {step}")
        estimated_tokens = self._estimated_tokens(messages, max_tokens)
        errors: list[RetryableProviderError] = []
        missing_key_envs: list[str] = []
        for model_name in model_names:
            model = self.config.models[model_name]
            if model.api_key_env and not os.environ.get(model.api_key_env):
                missing_key_envs.append(model.api_key_env)
                continue
            reservation_cost = self._cost(
                model,
                estimated_tokens - max_tokens,
                max_tokens,
            )
            meters = [self.cost_meter]
            if request_cost_meter is not None and request_cost_meter is not self.cost_meter:
                meters.append(request_cost_meter)
            for attempt in range(self.config.retries + 1):
                reservations: list[tuple[CostMeter, str]] = []
                try:
                    for meter in meters:
                        reservations.append((meter, meter.reserve(reservation_cost)))
                    self._limiters[model_name].acquire(estimated_tokens)
                    result = self._request(
                        model,
                        messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                except RetryableProviderError as error:
                    for meter, reservation_id in reversed(reservations):
                        meter.cancel(reservation_id)
                    errors.append(error)
                    if attempt < self.config.retries:
                        delay = min(
                            self.config.backoff_seconds * (2**attempt),
                            self.config.max_backoff_seconds,
                        )
                        self._sleep(delay)
                except (GatewayError, ValueError, TypeError, httpx.HTTPError):
                    for meter, reservation_id in reversed(reservations):
                        meter.cancel(reservation_id)
                    raise
                else:
                    actual_cost = self._cost(
                        model, result["input_tokens"], result["output_tokens"]
                    )
                    for index, (meter, reservation_id) in enumerate(reservations):
                        try:
                            meter.settle(reservation_id, actual_cost)
                        except BudgetExceededError:
                            for pending_meter, pending_id in reservations[index + 1 :]:
                                pending_meter.cancel(pending_id)
                            raise
                    return Completion(
                        text=result["text"],
                        model=model_name,
                        input_tokens=result["input_tokens"],
                        output_tokens=result["output_tokens"],
                        cost_usd=actual_cost,
                    )
        if errors and all(isinstance(error, UpstreamTimeoutError) for error in errors):
            raise UpstreamTimeoutError("All configured model attempts timed out")
        if errors and all(isinstance(error, RateLimitedError) for error in errors):
            raise RateLimitedError("All configured model attempts were rate limited")
        if not errors and missing_key_envs:
            missing = ", ".join(dict.fromkeys(missing_key_envs))
            raise ConfigurationError(
                f"No configured model is usable; set one of: {missing}"
            )
        details = "; ".join(str(error) for error in errors)
        if missing_key_envs:
            missing = ", ".join(dict.fromkeys(missing_key_envs))
            details += f"; skipped models missing environment keys: {missing}"
        raise GatewayError("All configured model attempts failed: " + details)

    def _request(
        self,
        model: ModelConfig,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        headers = {"content-type": "application/json"}
        if model.api_key_env:
            api_key = os.environ.get(model.api_key_env)
            if not api_key:
                raise ConfigurationError(
                    f"Environment variable {model.api_key_env} is required for {model.name}"
                )
            if model.provider == "anthropic":
                headers["x-api-key"] = api_key
                headers["anthropic-version"] = "2023-06-01"
            else:
                headers["authorization"] = f"Bearer {api_key}"

        if model.provider == "openai_compatible":
            url = model.base_url + "/chat/completions"
            payload: dict[str, Any] = {
                "model": model.model,
                "messages": list(messages),
                "temperature": temperature,
            }
            payload[model.max_output_tokens_parameter] = max_tokens
            if model.reasoning_effort is not None:
                payload["reasoning_effort"] = model.reasoning_effort
            if model.reasoning_format is not None:
                payload["reasoning_format"] = model.reasoning_format
        else:
            url = model.base_url + "/messages"
            system = "\n\n".join(
                message["content"] for message in messages if message["role"] == "system"
            )
            payload = {
                "model": model.model,
                "messages": [
                    {"role": message["role"], "content": message["content"]}
                    for message in messages
                    if message["role"] != "system"
                ],
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            if system:
                payload["system"] = system

        try:
            response = self._client.post(
                url,
                headers=headers,
                json=payload,
                timeout=model.timeout_seconds,
            )
        except httpx.TimeoutException as error:
            raise UpstreamTimeoutError(f"{model.name} request timed out") from error
        except httpx.TransportError as error:
            raise RetryableProviderError(f"{model.name} transport failed") from error

        if response.status_code == 429:
            raise RateLimitedError(f"{model.name} returned HTTP {response.status_code}")
        if response.status_code >= 500:
            raise RetryableProviderError(
                f"{model.name} returned HTTP {response.status_code}"
            )
        if response.is_error:
            raise ProviderError(f"{model.name} returned HTTP {response.status_code}")
        try:
            body = response.json()
        except ValueError as error:
            raise ProviderError(f"{model.name} returned invalid JSON") from error
        if not isinstance(body, dict):
            raise ProviderError(f"{model.name} returned an invalid response object")
        return self._parse_response(model, body)

    @staticmethod
    def _parse_response(model: ModelConfig, body: dict[str, Any]) -> dict[str, Any]:
        if model.provider == "openai_compatible":
            try:
                message = body["choices"][0]["message"]
                content = message["content"]
                usage = body["usage"]
                input_tokens = usage["prompt_tokens"]
                output_tokens = usage["completion_tokens"]
            except (KeyError, IndexError, TypeError) as error:
                raise ProviderError(f"{model.name} response is missing required fields") from error
            if isinstance(content, list):
                content = "".join(
                    item.get("text", "")
                    for item in content
                    if isinstance(item, dict) and item.get("type") == "text"
                )
        else:
            try:
                content = "".join(
                    item["text"]
                    for item in body["content"]
                    if item.get("type") == "text"
                )
                usage = body["usage"]
                input_tokens = usage["input_tokens"]
                output_tokens = usage["output_tokens"]
            except (KeyError, IndexError, TypeError) as error:
                raise ProviderError(f"{model.name} response is missing required fields") from error
        if not isinstance(content, str) or not content:
            raise ProviderError(f"{model.name} returned no text content")
        if (
            not isinstance(input_tokens, int)
            or not isinstance(output_tokens, int)
            or input_tokens < 0
            or output_tokens < 0
        ):
            raise ProviderError(f"{model.name} returned invalid token usage")
        return {
            "text": content,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }
