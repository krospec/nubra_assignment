from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence


BLENDED_INPUT_WEIGHT = 0.8
BLENDED_OUTPUT_WEIGHT = 0.2
CSV_FIELDS = (
    "understand",
    "draft",
    "verify",
    "quality",
    "accuracy",
    "hallucination_rate",
    "cost_per_answer_usd",
    "p50_ms",
    "p95_ms",
    "scenarios_run",
    "unknown_cost_requests",
    "search_cost_usd",
    "passed",
    "failure_reason",
)
REQUIRED_STEPS = ("understand", "draft", "verify")


@dataclass(frozen=True)
class EvaluationMetrics:
    quality: float
    accuracy: float
    hallucination_rate: float
    cost_per_answer_usd: float
    p50_ms: float
    p95_ms: float
    scenarios_run: int
    budget_exhausted: bool = False
    failure: str | None = None
    unknown_cost_requests: int = 0


@dataclass(frozen=True)
class SearchOutcome:
    selected_models: dict[str, str]
    metrics: EvaluationMetrics
    passed: bool
    budget_exhausted: bool
    search_cost_usd: float
    trials: list[dict[str, object]]


Evaluator = Callable[
    [Mapping[str, str], Sequence[Mapping[str, object]]],
    EvaluationMetrics,
]


def blended_price(
    input_cost_per_million_usd: float,
    output_cost_per_million_usd: float,
) -> float:
    return (
        input_cost_per_million_usd * BLENDED_INPUT_WEIGHT
        + output_cost_per_million_usd * BLENDED_OUTPUT_WEIGHT
    )


def quality_score(accuracy: float, hallucination_rate: float) -> float:
    if not 0 <= accuracy <= 1 or not 0 <= hallucination_rate <= 1:
        raise ValueError("Accuracy and hallucination rate must be between 0 and 1")
    return accuracy * (1 - hallucination_rate)


def _validate_metrics(metrics: EvaluationMetrics) -> None:
    values = (
        metrics.quality,
        metrics.accuracy,
        metrics.hallucination_rate,
        metrics.cost_per_answer_usd,
        metrics.p50_ms,
        metrics.p95_ms,
    )
    if any(not math.isfinite(value) for value in values):
        raise ValueError("Evaluation metrics must be finite")
    if not 0 <= metrics.quality <= 1:
        raise ValueError("Quality must be between 0 and 1")
    if not 0 <= metrics.accuracy <= 1:
        raise ValueError("Accuracy must be between 0 and 1")
    if not 0 <= metrics.hallucination_rate <= 1:
        raise ValueError("Hallucination rate must be between 0 and 1")
    if any(value < 0 for value in (metrics.cost_per_answer_usd, metrics.p50_ms, metrics.p95_ms)):
        raise ValueError("Cost and latency metrics must not be negative")
    if (
        not isinstance(metrics.scenarios_run, int)
        or isinstance(metrics.scenarios_run, bool)
        or metrics.scenarios_run < 0
    ):
        raise ValueError("scenarios_run must be a non-negative integer")
    if (
        not isinstance(metrics.unknown_cost_requests, int)
        or isinstance(metrics.unknown_cost_requests, bool)
        or metrics.unknown_cost_requests < 0
    ):
        raise ValueError("unknown_cost_requests must be a non-negative integer")
    if metrics.failure is not None and not isinstance(metrics.failure, str):
        raise ValueError("failure must be a string or None")


def greedy_search(
    candidates: Mapping[str, Sequence[str]],
    scenarios: Sequence[Mapping[str, object]],
    *,
    min_quality: float,
    evaluator: Evaluator,
    search_spent: Callable[[], float],
    screen_size: int = 6,
    blended_prices: Mapping[str, float] | None = None,
    progress: Callable[[str], None] | None = None,
    on_trial: Callable[[Sequence[Mapping[str, object]]], None] | None = None,
) -> SearchOutcome:
    if (
        isinstance(min_quality, bool)
        or not math.isfinite(min_quality)
        or not 0 <= min_quality <= 1
    ):
        raise ValueError("min_quality must be between 0 and 1")
    initial_spend = search_spent()
    if not math.isfinite(initial_spend) or initial_spend < 0:
        raise ValueError("Search spend must be finite and non-negative")
    if not scenarios:
        raise ValueError("At least one scenario is required")
    if (
        not isinstance(screen_size, int)
        or isinstance(screen_size, bool)
        or screen_size <= 0
    ):
        raise ValueError("screen_size must be a positive integer")
    if any(
        step not in candidates
        or isinstance(candidates[step], (str, bytes))
        or not candidates[step]
        for step in REQUIRED_STEPS
    ):
        raise ValueError("Candidates must include understand, draft, and verify models")

    ordered_candidates = {
        step: list(dict.fromkeys(candidates[step]))
        for step in REQUIRED_STEPS
    }
    if any(not models for models in ordered_candidates.values()):
        raise ValueError("Each pipeline step requires at least one candidate model")
    if any(not model for models in ordered_candidates.values() for model in models):
        raise ValueError("Candidate model names must not be empty")

    screen = _screen_subset(scenarios, min(screen_size, len(scenarios)))
    price_map = blended_prices or {}
    trials: list[dict[str, object]] = []
    detailed_trials: list[tuple[dict[str, str], EvaluationMetrics, bool]] = []
    visited: set[tuple[str, ...]] = set()
    budget_exhausted = False

    def run_combination(combo: dict[str, str]) -> tuple[EvaluationMetrics, bool]:
        nonlocal budget_exhausted
        key = tuple(combo[step] for step in REQUIRED_STEPS)
        if key in visited:
            raise RuntimeError("The optimizer attempted to repeat a model combination")
        visited.add(key)
        before = search_spent()
        trial_number = len(trials) + 1
        if progress is not None:
            models = ", ".join(f"{step}={combo[step]}" for step in REQUIRED_STEPS)
            progress(
                f"Trial {trial_number}: screening {models} "
                f"({len(screen)} scenarios)"
            )
        screen_metrics = evaluator(combo.copy(), screen)
        _validate_metrics(screen_metrics)
        final_metrics = screen_metrics
        passed = False
        if screen_metrics.budget_exhausted:
            budget_exhausted = True
        elif (
            screen_metrics.failure is None
            and screen_metrics.scenarios_run == len(screen)
            and screen_metrics.quality >= min_quality
        ):
            if len(screen) == len(scenarios):
                passed = True
            else:
                if progress is not None:
                    progress(
                        f"Trial {trial_number}: screen passed; evaluating all "
                        f"{len(scenarios)} scenarios"
                    )
                final_metrics = evaluator(combo.copy(), scenarios)
                _validate_metrics(final_metrics)
                passed = (
                    not final_metrics.budget_exhausted
                    and final_metrics.failure is None
                    and final_metrics.scenarios_run == len(scenarios)
                    and final_metrics.quality >= min_quality
                )
                budget_exhausted = budget_exhausted or final_metrics.budget_exhausted

        after = search_spent()
        if not math.isfinite(after) or after < before:
            raise ValueError("Search spend must be finite and monotonically increasing")
        trial = {
            **combo,
            "quality": final_metrics.quality,
            "accuracy": final_metrics.accuracy,
            "hallucination_rate": final_metrics.hallucination_rate,
            "cost_per_answer_usd": final_metrics.cost_per_answer_usd,
            "p50_ms": final_metrics.p50_ms,
            "p95_ms": final_metrics.p95_ms,
            "scenarios_run": final_metrics.scenarios_run,
            "unknown_cost_requests": final_metrics.unknown_cost_requests,
            "search_cost_usd": round(after - before, 8),
            "passed": passed,
            "failure_reason": final_metrics.failure or "",
        }
        trials.append(trial)
        detailed_trials.append((combo.copy(), final_metrics, passed))
        if on_trial is not None:
            on_trial(tuple(trials))
        if progress is not None:
            failure_note = (
                f"; failure={final_metrics.failure}" if final_metrics.failure else ""
            )
            progress(
                f"Trial {trial_number} complete: quality={final_metrics.quality:.3f}, "
                f"scenarios={final_metrics.scenarios_run}, "
                f"search_spend=${after - initial_spend:.6f}, passed={passed}"
                f"{failure_note}"
            )
        return final_metrics, passed

    current = {step: ordered_candidates[step][0] for step in REQUIRED_STEPS}
    current_metrics, current_passed = run_combination(current)
    if current_passed:
        return _outcome(
            current,
            current_metrics,
            True,
            budget_exhausted,
            search_spent(),
            trials,
        )

    selected: tuple[dict[str, str], EvaluationMetrics, bool] | None = None
    while not budget_exhausted:
        children: list[tuple[dict[str, str], EvaluationMetrics, bool]] = []
        for step in REQUIRED_STEPS:
            current_index = ordered_candidates[step].index(current[step])
            if current_index + 1 >= len(ordered_candidates[step]):
                continue
            child = current.copy()
            child[step] = ordered_candidates[step][current_index + 1]
            metrics, passed = run_combination(child)
            children.append((child, metrics, passed))
            if budget_exhausted:
                break

        passing = [item for item in children if item[2]]
        if passing:
            chosen = min(
                passing,
                key=lambda item: (
                    item[1].cost_per_answer_usd,
                    item[1].p95_ms,
                    _combination_price(item[0], price_map),
                ),
            )
            selected = (chosen[0], chosen[1], True)
            break
        if not children:
            break

        best_child = max(
            children,
            key=lambda item: (
                item[1].quality,
                item[1].failure is None,
                -item[1].cost_per_answer_usd,
                -_combination_price(item[0], price_map),
            ),
        )
        current = best_child[0]

    if selected is None:
        passing_trials = [trial for trial in detailed_trials if trial[2]]
        if passing_trials:
            selected = min(
                passing_trials,
                key=lambda item: (
                    item[1].cost_per_answer_usd,
                    item[1].p95_ms,
                    _combination_price(item[0], price_map),
                ),
            )
        elif detailed_trials:
            selected = max(
                detailed_trials,
                key=lambda item: (
                    item[1].scenarios_run,
                    item[1].quality,
                    item[1].failure is None,
                    -item[1].cost_per_answer_usd,
                    -item[1].p95_ms,
                ),
            )
        else:
            raise RuntimeError("The optimizer did not evaluate any combinations")

    return _outcome(
        selected[0],
        selected[1],
        selected[2],
        budget_exhausted,
        search_spent(),
        trials,
    )


def _screen_subset(
    scenarios: Sequence[Mapping[str, object]],
    count: int,
) -> list[Mapping[str, object]]:
    if count == len(scenarios):
        return list(scenarios)
    if count == 1:
        return [scenarios[0]]
    indexes = sorted({round(index * (len(scenarios) - 1) / (count - 1)) for index in range(count)})
    return [scenarios[index] for index in indexes]


def _combination_price(
    combo: Mapping[str, str],
    prices: Mapping[str, float],
) -> float:
    return sum(prices.get(model, 0.0) for model in combo.values())


def _outcome(
    models: Mapping[str, str],
    metrics: EvaluationMetrics,
    passed: bool,
    budget_exhausted: bool,
    search_cost_usd: float,
    trials: list[dict[str, object]],
) -> SearchOutcome:
    return SearchOutcome(
        selected_models=dict(models),
        metrics=metrics,
        passed=passed,
        budget_exhausted=budget_exhausted,
        search_cost_usd=search_cost_usd,
        trials=trials,
    )