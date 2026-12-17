from __future__ import annotations

import logging
import math
import os
import random
import threading
import time
import uuid
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import httpx
import yaml

logger = logging.getLogger(__name__)


class GatewayError(RuntimeError):
    request_cost_usd: float | None = None


class ConfigurationError(GatewayError):
    pass


class BudgetExceededError(GatewayError):
    pass


class ProviderError(GatewayError):
    pass


class RetryableProviderError(ProviderError):
    def __init__(self, message: str, *, billed_uncertain: bool = True) -> None:
        super().__init__(message)
        self.billed_uncertain = billed_uncertain


class RateLimitedError(RetryableProviderError):
    def __init__(
        self,
        message: str,
        *,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message, billed_uncertain=False)
        self.retry_after = retry_after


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
    send_temperature: bool = False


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


def _normalize_model_entries(
    raw_models: Any,
    defaults: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    if isinstance(raw_models, dict):
        return raw_models
    if not isinstance(raw_models, list):
        raise ConfigurationError("Configuration requires a models mapping or list")

    models: dict[str, dict[str, Any]] = {}
    for index, entry in enumerate(raw_models):
        if not isinstance(entry, dict):
            raise ConfigurationError(f"Model entry {index} must be a mapping")
        name = entry.get("id")
        if not isinstance(name, str) or not name.strip():
            raise ConfigurationError(f"Model entry {index} requires a non-empty id")
        name = name.strip()
        if name in models:
            raise ConfigurationError(f"Model id {name} is duplicated")

        api = entry.get("api")
        if not isinstance(api, str) or api not in {"openai", "anthropic"}:
            raise ConfigurationError(f"Unsupported api for model {name}: {api}")
        prices = entry.get("price_per_million_tokens")
        limits = entry.get("limits")
        if not isinstance(prices, dict) or not isinstance(limits, dict):
            raise ConfigurationError(
                f"Model {name} requires price_per_million_tokens and limits mappings"
            )
        models[name] = {
            "provider": "anthropic" if api == "anthropic" else "openai_compatible",
            "base_url": entry.get("base_url"),
            "base_url_env": entry.get("base_url_env"),
            "api_key_env": entry.get("api_key_env"),
            "model": entry.get("model"),
            "input_cost_per_million_usd": prices.get("input"),
            "output_cost_per_million_usd": prices.get("output"),
            "rpm": limits.get("requests_per_minute"),
            "tpm": limits.get("tokens_per_minute"),
            "timeout_seconds": entry.get(
                "timeout_s",
                entry.get(
                    "timeout_seconds",
                    defaults.get(
                        "timeout_s",
                        defaults.get("timeout_seconds", 90),
                    ),
                ),
            ),
            "max_output_tokens_parameter": entry.get(
                "max_output_tokens_parameter",
                "max_tokens",
            ),
            "send_temperature": entry.get("send_temperature", False),
            "reasoning_effort": entry.get("reasoning_effort"),
            "reasoning_format": entry.get("reasoning_format"),
        }
    return models


def load_config(path: Path) -> GatewayConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ConfigurationError("Model configuration must be a YAML mapping")

    defaults = raw.get("defaults")
    models_section = raw.get("models")
    routes_raw = raw.get("routes")
    if "defaults" in raw and not isinstance(defaults, dict):
        raise ConfigurationError("Configuration defaults must be a mapping")
    defaults = {
        "budget_usd": 5.0,
        "retries": 3,
        "backoff_seconds": 2.0,
        "max_backoff_seconds": 16.0,
        "timeout_seconds": 90,
        "timeout_s": 90,
        **(defaults or {}),
    }
    models_raw = _normalize_model_entries(models_section, defaults)
    if not models_raw:
        raise ConfigurationError("Configuration requires at least one model")

    models: dict[str, ModelConfig] = {}
    for name, value in models_raw.items():
        if not isinstance(value, dict):
            raise ConfigurationError(f"Model {name} must be a mapping")
        provider = value.get("provider")
        if not isinstance(provider, str) or provider not in {
            "openai_compatible",
            "anthropic",
        }:
            raise ConfigurationError(f"Unsupported provider for model {name}: {provider}")
        api_key_env = value.get("api_key_env")
        if api_key_env is not None and not isinstance(api_key_env, str):
            raise ConfigurationError(f"api_key_env for model {name} must be a string or null")
        if provider == "anthropic" and not api_key_env:
            raise ConfigurationError(f"Anthropic model {name} requires api_key_env")
        max_output_tokens_parameter = value.get(
            "max_output_tokens_parameter", "max_tokens"
        )
        if not isinstance(max_output_tokens_parameter, str) or max_output_tokens_parameter not in {
            "max_tokens",
            "max_completion_tokens",
        }:
            raise ConfigurationError(
                f"{name}.max_output_tokens_parameter must be max_tokens "
                "or max_completion_tokens"
            )
        reasoning_effort = value.get("reasoning_effort")
        if reasoning_effort is not None and (
            not isinstance(reasoning_effort, str)
            or reasoning_effort not in {"low", "medium", "high"}
        ):
            raise ConfigurationError(
                f"{name}.reasoning_effort must be low, medium, high, or omitted"
            )
        reasoning_format = value.get("reasoning_format")
        if reasoning_format is not None and (
            not isinstance(reasoning_format, str)
            or reasoning_format not in {"parsed", "raw", "hidden"}
        ):
            raise ConfigurationError(
                f"{name}.reasoning_format must be parsed, raw, hidden, or omitted"
            )
        send_temperature = value.get("send_temperature", False)
        if not isinstance(send_temperature, bool):
            raise ConfigurationError(f"{name}.send_temperature must be a boolean")
        if provider == "anthropic" and (
            max_output_tokens_parameter != "max_tokens"
            or reasoning_effort is not None
            or reasoning_format is not None
        ):
            raise ConfigurationError(
                f"{name} uses Anthropic; OpenAI-compatible request options are not supported"
            )

        base_url = value.get("base_url")
        base_url_env = value.get("base_url_env")
        if base_url_env is not None:
            if not isinstance(base_url_env, str) or not base_url_env.strip():
                raise ConfigurationError(f"{name}.base_url_env must be a non-empty string")
            configured_base_url = os.environ.get(base_url_env, "").strip()
            if configured_base_url:
                base_url = configured_base_url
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
                value.get(
                    "timeout_seconds",
                    defaults.get("timeout_s", defaults["timeout_seconds"]),
                ),
                f"{name}.timeout_seconds",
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
            send_temperature=send_temperature,
        )

    if routes_raw is None:
        routes_raw = {}
    if not isinstance(routes_raw, dict):
        raise ConfigurationError("Configuration routes must be a mapping")

    default_model_order = sorted(
        models,
        key=lambda name: (
            0.8 * models[name].input_cost_per_million_usd
            + 0.2 * models[name].output_cost_per_million_usd,
            name,
        ),
    )
    routes: dict[str, list[str]] = {}
    for step in ("understand", "draft", "verify"):
        routes_raw.setdefault(step, default_model_order.copy())
    for step, value in routes_raw.items():
        if not isinstance(value, list) or not value:
            raise ConfigurationError(f"Route {step} must contain at least one model")
        if any(not isinstance(model_name, str) or model_name not in models for model_name in value):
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
    if selected.get("selection_status") != "passed" or selected.get("passed") is not True:
        logger.warning(
            "Ignoring selected model routes that have not passed full evaluation"
        )
        return
    steps = selected.get("steps")
    fallbacks = selected.get("fallbacks")
    if not isinstance(steps, dict) or not isinstance(fallbacks, dict):
        raise ConfigurationError("Selected model configuration requires steps and fallbacks")
    if set(steps) != set(config.routes) or set(fallbacks) != set(config.routes):
        logger.warning(
            "Ignoring stale selected model routes whose step set differs from models.yaml"
        )
        return

    updated_routes: dict[str, list[str]] = {}
    for step, configured_route in config.routes.items():
        primary = steps[step]
        fallback_models = fallbacks[step]
        if not isinstance(primary, str) or not isinstance(fallback_models, list):
            raise ConfigurationError(f"Selected model route {step} is malformed")
        if any(not isinstance(model, str) for model in fallback_models):
            raise ConfigurationError(f"Selected model fallbacks for {step} must be strings")
        requested = [primary, *fallback_models]
        missing_models = [model for model in requested if model not in config.models]
        if missing_models:
            logger.warning(
                "Ignoring stale selected model routes for %s; models are no longer "
                "configured: %s",
                step,
                ", ".join(missing_models),
            )
            return
        if len(set(requested)) != len(requested):
            raise ConfigurationError(f"Selected model route {step} contains duplicates")
        if any(model not in configured_route for model in requested):
            logger.warning(
                "Ignoring stale selected model routes for %s; a model is outside its "
                "configured route",
                step,
            )
            return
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

    def refund(self, amount: float) -> None:
        if amount < 0:
            raise ValueError("Refund amount must not be negative")
        with self._lock:
            now = self._clock()
            elapsed = max(0.0, now - self._updated_at)
            self._tokens = min(
                self.capacity,
                self._tokens + elapsed * self.refill_per_second + amount,
            )
            self._updated_at = now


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

    def ensure_can_afford(self, amount_usd: float) -> None:
        if not math.isfinite(amount_usd) or amount_usd < 0:
            raise ValueError("Reservation estimate must be finite and non-negative")
        amount = Decimal(str(amount_usd))
        with self._lock:
            total_reserved = sum(self._reservations.values(), Decimal("0"))
            if self._spent_usd + total_reserved + amount > self.budget_usd:
                raise BudgetExceededError("Request would exceed the configured LLM budget")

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
        self._client = httpx.Client(
            transport=transport,
            limits=httpx.Limits(max_connections=50, max_keepalive_connections=25),
        )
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
        prompt_ceiling = sum(
            len(str(message.get("content", "")).encode("utf-8")) + 16
            for message in messages
        )
        return prompt_ceiling + max_tokens

    @staticmethod
    def _estimated_tpm_tokens(messages: Sequence[Mapping[str, str]], max_tokens: int) -> int:
        prompt_estimate = sum(
            math.ceil(len(str(message.get("content", ""))) / 2.8) + 16
            for message in messages
        )
        return prompt_estimate + max_tokens

    @staticmethod
    def _cost(model: ModelConfig, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens * model.input_cost_per_million_usd
            + output_tokens * model.output_cost_per_million_usd
        ) / 1_000_000.0

    def _has_usable_fallback(self, remaining_models: Sequence[str]) -> bool:
        for candidate_name in remaining_models:
            candidate = self.config.models[candidate_name]
            if not candidate.api_key_env or os.environ.get(candidate.api_key_env, "").strip():
                return True
        return False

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
        budget_estimated_tokens = self._estimated_tokens(messages, max_tokens)
        tpm_estimated_tokens = self._estimated_tpm_tokens(messages, max_tokens)
        errors: list[GatewayError] = []
        missing_key_envs: list[str] = []
        for model_index, model_name in enumerate(model_names):
            model = self.config.models[model_name]
            if model.api_key_env and not os.environ.get(model.api_key_env, "").strip():
                missing_key_envs.append(model.api_key_env)
                continue
            limiter = self._limiters[model_name]
            if tpm_estimated_tokens > limiter.tokens.capacity:
                errors.append(
                    RateLimitedError(f"{model_name} TPM capacity is too small")
                )
                continue
            reservation_cost = self._cost(
                model,
                budget_estimated_tokens - max_tokens,
                max_tokens,
            )
            meters = [self.cost_meter]
            if request_cost_meter is not None and request_cost_meter is not self.cost_meter:
                meters.append(request_cost_meter)
            has_fallback = self._has_usable_fallback(model_names[model_index + 1 :])
            for attempt in range(self.config.retries + 1):
                reservations: list[tuple[CostMeter, str]] = []
                tokens_acquired = False
                request_sent = False
                try:
                    for meter in meters:
                        meter.ensure_can_afford(reservation_cost)
                    try:
                        limiter.acquire(tpm_estimated_tokens)
                        tokens_acquired = True
                    except ValueError as error:
                        raise RateLimitedError(
                            f"{model_name} rate-limit bucket cannot admit this request"
                        ) from error
                    for meter in meters:
                        reservations.append((meter, meter.reserve(reservation_cost)))
                    request_sent = True
                    result = self._request(
                        model,
                        messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                except RateLimitedError as error:
                    for meter, reservation_id in reversed(reservations):
                        meter.cancel(reservation_id)
                    if tokens_acquired:
                        limiter.tokens.refund(tpm_estimated_tokens)
                    errors.append(error)
                    if attempt >= self.config.retries:
                        break
                    if has_fallback:
                        if error.retry_after is not None and error.retry_after <= 5 and attempt == 0:
                            self._sleep(error.retry_after + random.uniform(0.05, 0.25))
                        else:
                            break
                    else:
                        if error.retry_after is not None:
                            delay = min(error.retry_after, self.config.max_backoff_seconds) + random.uniform(0.05, 0.25)
                        else:
                            delay = min(
                                self.config.backoff_seconds * (2**attempt),
                                self.config.max_backoff_seconds,
                            ) * random.uniform(0.75, 1.25)
                        self._sleep(delay)
                except RetryableProviderError as error:
                    for meter, reservation_id in reversed(reservations):
                        if error.billed_uncertain:
                            meter.settle(reservation_id, reservation_cost)
                        else:
                            meter.cancel(reservation_id)
                    if tokens_acquired and not error.billed_uncertain:
                        limiter.tokens.refund(tpm_estimated_tokens)
                    errors.append(error)
                    if isinstance(error, UpstreamTimeoutError):
                        break
                    if attempt < self.config.retries:
                        delay = min(
                            self.config.backoff_seconds * (2**attempt),
                            self.config.max_backoff_seconds,
                        ) * random.uniform(0.75, 1.25)
                        self._sleep(delay)
                except ProviderError as error:
                    # Usage is unavailable; retain the full reservation as a conservative estimate.
                    for meter, reservation_id in reversed(reservations):
                        meter.settle(reservation_id, reservation_cost)
                    errors.append(error)
                    break
                except (GatewayError, ValueError, TypeError, httpx.HTTPError):
                    for meter, reservation_id in reversed(reservations):
                        meter.cancel(reservation_id)
                    if tokens_acquired and not request_sent:
                        limiter.tokens.refund(tpm_estimated_tokens)
                        limiter.requests.refund(1)
                    raise
                else:
                    actual_tokens = result["input_tokens"] + result["output_tokens"]
                    limiter.tokens.refund(max(0, tpm_estimated_tokens - actual_tokens))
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
            api_key = os.environ.get(model.api_key_env, "").strip()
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
            }
            if model.send_temperature:
                payload["temperature"] = temperature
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
            }
            if model.send_temperature:
                payload["temperature"] = temperature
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
            raise UpstreamTimeoutError(
                f"{model.name} request timed out",
                billed_uncertain=not isinstance(error, httpx.ConnectTimeout),
            ) from error
        except httpx.ConnectError as error:
            raise RetryableProviderError(
                f"{model.name} connection failed",
                billed_uncertain=False,
            ) from error
        except httpx.TransportError as error:
            raise RetryableProviderError(f"{model.name} transport failed") from error

        if response.status_code == 429:
            retry_after: float | None = None
            header = response.headers.get("retry-after")
            if header is not None:
                try:
                    parsed_retry_after = float(header)
                except ValueError:
                    parsed_retry_after = -1.0
                if math.isfinite(parsed_retry_after) and parsed_retry_after >= 0:
                    retry_after = parsed_retry_after
            raise RateLimitedError(
                f"{model.name} returned HTTP {response.status_code}",
                retry_after=retry_after,
            )
        if response.status_code >= 500:
            raise RetryableProviderError(
                f"{model.name} returned HTTP {response.status_code}",
                billed_uncertain=response.status_code not in {502, 503},
            )
        if response.is_error:
            snippet = " ".join(response.text.split())[:200]
            suffix = f": {snippet}" if snippet else ""
            raise ProviderError(
                f"{model.name} returned HTTP {response.status_code}{suffix}"
            )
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