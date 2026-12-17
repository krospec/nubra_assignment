from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sqlite3
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

import yaml

from eval.scoring import (
    load_pages,
    load_scenarios,
    score_scenario,
    summarize,
    validate_expected_citations,
)
from llm.gateway import (
    BudgetExceededError,
    Completion,
    CostMeter,
    GatewayConfig,
    GatewayError,
    LLMGateway,
    ModelConfig,
    load_config,
)
from llm.pipeline import CompliancePipeline, PipelineError
from optimize.search import (
    CSV_FIELDS,
    REQUIRED_STEPS,
    EvaluationMetrics,
    Evaluator,
    SearchOutcome,
    blended_price,
    greedy_search,
    quality_score,
)


class GatewayBackend(Protocol):
    config: GatewayConfig
    cost_meter: CostMeter

    def complete(
        self,
        step: str,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        request_cost_meter: CostMeter | None = None,
    ) -> Completion: ...

    def close(self) -> None: ...


class PipelineBackend(Protocol):
    def run(
        self,
        scenario: str,
        *,
        max_cost_usd: float | None = None,
    ) -> dict[str, Any]: ...


class CachedLLMGateway(LLMGateway):
    """Reuse exact step responses during optimizer screening and full evaluation."""

    def __init__(
        self,
        gateway: GatewayBackend,
        *,
        cache_path: Path | None = None,
    ) -> None:
        self._gateway = gateway
        self.config = gateway.config
        self.cost_meter = gateway.cost_meter
        self._response_cache: dict[tuple[object, ...], tuple[Completion, float]] = {}
        self._latency_local = threading.local()
        self._cache_lock = threading.Lock()
        self._cache_database: sqlite3.Connection | None = None
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._cache_database = sqlite3.connect(
                cache_path,
                check_same_thread=False,
            )
            self._cache_database.execute(
                """
                CREATE TABLE IF NOT EXISTS responses (
                    cache_key TEXT PRIMARY KEY,
                    completion_json TEXT NOT NULL,
                    latency_ms REAL NOT NULL
                )
                """
            )
            self._cache_database.commit()

    def close(self) -> None:
        try:
            if self._cache_database is not None:
                self._cache_database.close()
        finally:
            self._gateway.close()

    def begin_request(self) -> None:
        self._latency_local.replayed_ms = 0.0

    @property
    def replayed_latency_ms(self) -> float:
        return float(getattr(self._latency_local, "replayed_ms", 0.0))

    def complete(
        self,
        step: str,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        request_cost_meter: CostMeter | None = None,
    ) -> Completion:
        messages_json = json.dumps(
            list(messages),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        route = list(self.config.routes.get(step, []))
        model_fingerprints = tuple(
            (
                model_name,
                getattr(model, "provider", ""),
                getattr(model, "base_url", ""),
                getattr(model, "model", ""),
                float(getattr(model, "input_cost_per_million_usd", 0.0)),
                float(getattr(model, "output_cost_per_million_usd", 0.0)),
                getattr(model, "max_output_tokens_parameter", "max_tokens"),
                getattr(model, "reasoning_effort", None),
                getattr(model, "reasoning_format", None),
                bool(getattr(model, "send_temperature", False)),
            )
            for model_name in route
            for model in (self.config.models.get(model_name),)
        )
        key = (
            step,
            model_fingerprints,
            hashlib.sha256(messages_json.encode("utf-8")).hexdigest(),
            max_tokens,
            float(temperature),
        )
        key_json = json.dumps(key, sort_keys=True, separators=(",", ":"))
        with self._cache_lock:
            cached = self._response_cache.get(key)
            if cached is None and self._cache_database is not None:
                row = self._cache_database.execute(
                    "SELECT completion_json, latency_ms FROM responses WHERE cache_key = ?",
                    (key_json,),
                ).fetchone()
                if row is not None:
                    try:
                        completion_data = json.loads(row[0])
                        completion = Completion(**completion_data)
                        cached = (completion, float(row[1]))
                        self._response_cache[key] = cached
                    except (ValueError, TypeError):
                        cached = None
        if cached is None:
            started = time.perf_counter()
            result = self._gateway.complete(
                step,
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                request_cost_meter=request_cost_meter,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000
            used_fallback = result.model in route[1:]
            if not used_fallback:
                with self._cache_lock:
                    self._response_cache[key] = (result, elapsed_ms)
                    if self._cache_database is not None:
                        completion_json = json.dumps(
                            {
                                "text": result.text,
                                "model": result.model,
                                "input_tokens": result.input_tokens,
                                "output_tokens": result.output_tokens,
                                "cost_usd": result.cost_usd,
                            },
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        self._cache_database.execute(
                            "INSERT OR REPLACE INTO responses "
                            "(cache_key, completion_json, latency_ms) VALUES (?, ?, ?)",
                            (key_json, completion_json, elapsed_ms),
                        )
                        self._cache_database.commit()
            return result
        completion, elapsed_ms = cached
        if request_cost_meter is not None:
            reservation = request_cost_meter.reserve(completion.cost_usd)
            request_cost_meter.settle(reservation, completion.cost_usd)
        self._latency_local.replayed_ms = self.replayed_latency_ms + elapsed_ms
        return completion


def build_candidates(
    models_config: Mapping[str, ModelConfig],
    routes: Mapping[str, Sequence[str]],
) -> tuple[dict[str, list[str]], dict[str, float]]:
    candidates: dict[str, list[str]] = {}
    prices: dict[str, float] = {}
    for step in REQUIRED_STEPS:
        route = routes.get(step)
        if not route:
            raise ValueError(f"Model configuration requires a route for {step}")
        model_names = list(dict.fromkeys(route))
        unknown = [name for name in model_names if name not in models_config]
        if unknown:
            raise ValueError(f"Route {step} references unknown models: {', '.join(unknown)}")
        for model_name in model_names:
            model = models_config[model_name]
            prices[model_name] = blended_price(
                model.input_cost_per_million_usd,
                model.output_cost_per_million_usd,
            )
        candidates[step] = sorted(model_names, key=lambda name: (prices[name], name))
    return candidates, prices


def _extract_request_cost(
    error: BaseException,
    *,
    gateway: CachedLLMGateway,
    spend_before: float,
) -> float | None:
    request_cost = getattr(error, "request_cost_usd", None)
    if (
        not isinstance(request_cost, (int, float))
        or isinstance(request_cost, bool)
        or not math.isfinite(request_cost)
        or request_cost < 0
    ):
        delta = gateway.cost_meter.spent_usd - spend_before
        return delta if math.isfinite(delta) and delta > 0 else None
    return float(request_cost)


def _make_evaluator(
    pipeline: PipelineBackend,
    gateway: CachedLLMGateway,
    pages: Sequence[Mapping[str, Any]],
    candidates: Mapping[str, Sequence[str]],
    *,
    budget_usd: float,
) -> Evaluator:
    def evaluate(
        combo: Mapping[str, str],
        scenarios: Sequence[Mapping[str, object]],
    ) -> EvaluationMetrics:
        for step in REQUIRED_STEPS:
            selected = combo[step]
            gateway.config.routes[step] = [selected] + [
                model_name for model_name in candidates[step] if model_name != selected
            ]

        scenario_results: list[dict[str, Any]] = []
        exhausted = False
        failures: list[str] = []
        spend_before = gateway.cost_meter.spent_usd
        for scenario in scenarios:
            scenario_text = scenario.get("scenario")
            scenario_id = scenario.get("id")
            if not isinstance(scenario_text, str) or not isinstance(scenario_id, str):
                raise ValueError("Evaluation scenarios require string id and scenario fields")
            request_spend_before = gateway.cost_meter.spent_usd
            gateway.begin_request()
            started = time.perf_counter()
            try:
                response = pipeline.run(scenario_text, max_cost_usd=budget_usd)
            except BudgetExceededError as error:
                exhausted = True
                failures.append(f"{scenario_id}: {type(error).__name__}: {error}")
                latency_ms = (
                    (time.perf_counter() - started) * 1000
                    + gateway.replayed_latency_ms
                )
                scenario_results.append(
                    _failed_scenario_result(
                        scenario,
                        latency_ms=latency_ms,
                        cost_usd=_extract_request_cost(
                            error,
                            gateway=gateway,
                            spend_before=request_spend_before,
                        ),
                    )
                )
                break
            except (GatewayError, PipelineError) as error:
                failures.append(f"{scenario_id}: {type(error).__name__}: {error}")
                latency_ms = (
                    (time.perf_counter() - started) * 1000
                    + gateway.replayed_latency_ms
                )
                scenario_results.append(
                    _failed_scenario_result(
                        scenario,
                        latency_ms=latency_ms,
                        cost_usd=_extract_request_cost(
                            error,
                            gateway=gateway,
                            spend_before=request_spend_before,
                        ),
                    )
                )
                continue
            latency_ms = (
                (time.perf_counter() - started) * 1000
                + gateway.replayed_latency_ms
            )
            scenario_results.append(
                score_scenario(
                    scenario,
                    response,
                    pages,
                    latency_ms=latency_ms,
                )
            )

        if not scenario_results:
            return EvaluationMetrics(
                quality=0.0,
                accuracy=0.0,
                hallucination_rate=0.0,
                cost_per_answer_usd=(
                    (gateway.cost_meter.spent_usd - spend_before) / len(scenarios)
                    if scenarios
                    else 0.0
                ),
                p50_ms=0.0,
                p95_ms=0.0,
                scenarios_run=0,
                budget_exhausted=exhausted,
                failure="; ".join(failures) or None,
            )
        summary = summarize(scenario_results)
        return EvaluationMetrics(
            quality=quality_score(summary["accuracy"], summary["hallucination_rate"]),
            accuracy=summary["accuracy"],
            hallucination_rate=summary["hallucination_rate"],
            cost_per_answer_usd=summary["average_cost_usd"] or 0.0,
            p50_ms=summary["p50_latency_ms"],
            p95_ms=summary["p95_latency_ms"],
            scenarios_run=len(scenario_results),
            budget_exhausted=exhausted,
            failure="; ".join(failures) or None,
            unknown_cost_requests=int(summary["unknown_cost_requests"] or 0),
        )

    return evaluate


def _failed_scenario_result(
    scenario: Mapping[str, object],
    *,
    latency_ms: float,
    cost_usd: float | None,
) -> dict[str, Any]:
    must_include = scenario.get("must_include", [])
    categories = scenario.get("category", [])
    return {
        "scenario_id": scenario.get("id", ""),
        "category": (
            ",".join(item for item in categories if isinstance(item, str))
            if isinstance(categories, list)
            else ""
        ),
        "accuracy": 0.0,
        "coverage": 0.0,
        "hallucination_rate": 0.0,
        "cost_usd": cost_usd,
        "latency_ms": latency_ms,
        "claims": 0,
        "hallucinated_claims": 0,
        "points_correct": 0,
        "points_covered": 0,
        "points_total": len(must_include) if isinstance(must_include, list) else 0,
    }


def optimize_project(
    *,
    scenarios_path: Path,
    models_path: Path,
    pages_path: Path,
    index_directory: Path,
    search_config_path: Path,
    pipeline_config_path: Path,
    min_quality: float,
    budget_usd: float,
    screen_size: int,
    selected_path: Path,
    report_path: Path,
    progress: Callable[[str], None] | None = None,
) -> SearchOutcome:
    if not math.isfinite(budget_usd) or budget_usd <= 0:
        raise ValueError("budget_usd must be finite and positive")
    scenarios = load_scenarios(scenarios_path)
    pages = load_pages(pages_path)
    validate_expected_citations(scenarios, pages)
    config = load_config(models_path)
    candidates, prices = build_candidates(config.models, config.routes)

    base_gateway = LLMGateway(models_path, total_budget_usd=budget_usd)
    gateway = CachedLLMGateway(
        base_gateway,
        cache_path=report_path.with_name("optimizer_cache.sqlite3"),
    )
    try:
        pipeline = CompliancePipeline.from_project(
            gateway,
            index_directory=index_directory,
            search_config_path=search_config_path,
            settings_path=pipeline_config_path,
        )
        outcome = greedy_search(
            candidates,
            scenarios,
            min_quality=min_quality,
            evaluator=_make_evaluator(
                pipeline,
                gateway,
                pages,
                candidates,
                budget_usd=budget_usd,
            ),
            search_spent=lambda: base_gateway.cost_meter.spent_usd,
            screen_size=screen_size,
            blended_prices=prices,
            progress=progress,
            on_trial=lambda trials: write_report(report_path, trials),
        )
    finally:
        gateway.close()

    write_report(report_path, outcome.trials)
    write_selected(
        selected_path,
        outcome,
        candidates,
        min_quality=min_quality,
        budget_usd=budget_usd,
    )
    return outcome


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            tmp_path = Path(file.name)
            file.write(content)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def write_report(path: Path, trials: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            tmp_path = Path(file.name)
            writer = csv.DictWriter(file, fieldnames=CSV_FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(trials)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def write_selected(
    path: Path,
    outcome: SearchOutcome,
    candidates: Mapping[str, Sequence[str]],
    *,
    min_quality: float,
    budget_usd: float,
) -> None:
    metrics = outcome.metrics
    selected = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "min_quality": round(min_quality, 6),
        "budget_usd": round(budget_usd, 8),
        "passed": outcome.passed,
        "selection_status": "passed" if outcome.passed else "best_effort",
        "budget_exhausted": outcome.budget_exhausted,
        "search_cost_usd": round(outcome.search_cost_usd, 8),
        "quality_formula": "accuracy * (1 - hallucination_rate)",
        "steps": outcome.selected_models,
        "fallbacks": {
            step: [model for model in candidates[step] if model != primary]
            for step, primary in outcome.selected_models.items()
        },
        "metrics": {
            "quality": round(metrics.quality, 6),
            "accuracy": round(metrics.accuracy, 6),
            "hallucination_rate": round(metrics.hallucination_rate, 6),
            "cost_per_answer_usd": round(metrics.cost_per_answer_usd, 8),
            "p50_ms": round(metrics.p50_ms, 2),
            "p95_ms": round(metrics.p95_ms, 2),
            "scenarios_run": metrics.scenarios_run,
            "unknown_cost_requests": metrics.unknown_cost_requests,
            "failure_reason": metrics.failure,
        },
    }
    _atomic_write_text(
        path,
        yaml.safe_dump(selected, sort_keys=False, allow_unicode=True),
    )