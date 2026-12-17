from __future__ import annotations

import csv
import hashlib
import json
import math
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
    GatewayError,
    GatewayConfig,
    LLMGateway,
    ModelConfig,
    load_config,
)
from llm.pipeline import CompliancePipeline, PipelineError
from optimize.search import (
    CSV_FIELDS,
    Evaluator,
    REQUIRED_STEPS,
    EvaluationMetrics,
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

    def __init__(self, gateway: GatewayBackend) -> None:
        self._gateway = gateway
        self.config = gateway.config
        self.cost_meter = gateway.cost_meter
        self._response_cache: dict[tuple[object, ...], tuple[Completion, float]] = {}
        self._replayed_latency_ms = 0.0

    def close(self) -> None:
        self._gateway.close()

    def begin_request(self) -> None:
        self._replayed_latency_ms = 0.0

    @property
    def replayed_latency_ms(self) -> float:
        return self._replayed_latency_ms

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
        key = (
            step,
            tuple(self.config.routes.get(step, [])),
            hashlib.sha256(messages_json.encode("utf-8")).hexdigest(),
            max_tokens,
            temperature,
        )
        cached = self._response_cache.get(key)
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
            self._response_cache[key] = (result, elapsed_ms)
            return result
        completion, elapsed_ms = cached
        if request_cost_meter is not None:
            reservation = request_cost_meter.reserve(completion.cost_usd)
            request_cost_meter.settle(reservation, completion.cost_usd)
        self._replayed_latency_ms += elapsed_ms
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
        failure: str | None = None
        attempted = 0
        spend_before = gateway.cost_meter.spent_usd
        for scenario in scenarios:
            scenario_text = scenario.get("scenario")
            scenario_id = scenario.get("id")
            if not isinstance(scenario_text, str) or not isinstance(scenario_id, str):
                raise ValueError("Evaluation scenarios require string id and scenario fields")
            attempted += 1
            gateway.begin_request()
            started = time.perf_counter()
            try:
                response = pipeline.run(scenario_text, max_cost_usd=budget_usd)
            except BudgetExceededError:
                exhausted = True
                break
            except (GatewayError, PipelineError) as error:
                failure = f"{scenario_id}: {type(error).__name__}: {error}"
                break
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
                    (gateway.cost_meter.spent_usd - spend_before) / attempted
                    if attempted
                    else 0.0
                ),
                p50_ms=0.0,
                p95_ms=0.0,
                scenarios_run=0,
                budget_exhausted=exhausted,
                failure=failure,
            )
        summary = summarize(scenario_results)
        return EvaluationMetrics(
            quality=quality_score(summary["accuracy"], summary["hallucination_rate"]),
            accuracy=summary["accuracy"],
            hallucination_rate=summary["hallucination_rate"],
            cost_per_answer_usd=summary["average_cost_usd"],
            p50_ms=summary["p50_latency_ms"],
            p95_ms=summary["p95_latency_ms"],
            scenarios_run=len(scenario_results),
            budget_exhausted=exhausted,
            failure=failure,
        )

    return evaluate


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

    with LLMGateway(models_path, total_budget_usd=budget_usd) as base_gateway:
        gateway = CachedLLMGateway(base_gateway)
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
        )

    write_report(report_path, outcome.trials)
    write_selected(
        selected_path,
        outcome,
        candidates,
        min_quality=min_quality,
        budget_usd=budget_usd,
    )
    return outcome


def write_report(path: Path, trials: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(trials)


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
            "failure_reason": metrics.failure,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(selected, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
