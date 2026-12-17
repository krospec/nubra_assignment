from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Mapping, Sequence

from llm.gateway import Completion, CostMeter, GatewayConfig, ModelConfig
from llm.pipeline import PipelineOutputError
from optimize.runner import (
    CachedLLMGateway,
    _make_evaluator,
    build_candidates,
    write_report,
    write_selected,
)
from optimize.search import (
    EvaluationMetrics,
    SearchOutcome,
    blended_price,
    greedy_search,
    quality_score,
)


class OptimizerTests(unittest.TestCase):
    def test_blended_price_uses_input_and_output_weights(self) -> None:
        self.assertAlmostEqual(blended_price(1.0, 5.0), 1.8)
        self.assertAlmostEqual(quality_score(0.9, 0.1), 0.81)

    def test_candidates_are_sorted_by_configured_blended_price(self) -> None:
        low = ModelConfig(
            name="low",
            provider="openai_compatible",
            base_url="https://models.test/v1",
            model="low",
            api_key_env=None,
            rpm=60,
            tpm=60000,
            timeout_seconds=30,
            input_cost_per_million_usd=1,
            output_cost_per_million_usd=1,
        )
        high = ModelConfig(
            name="high",
            provider="anthropic",
            base_url="https://models.test/v1",
            model="high",
            api_key_env="MODEL_KEY",
            rpm=60,
            tpm=60000,
            timeout_seconds=30,
            input_cost_per_million_usd=5,
            output_cost_per_million_usd=15,
        )
        candidates, prices = build_candidates(
            {"low": low, "high": high},
            {
                "understand": ["high", "low"],
                "draft": ["high", "low"],
                "verify": ["high", "low"],
            },
        )

        self.assertEqual(candidates["draft"], ["low", "high"])
        self.assertLess(prices["low"], prices["high"])

    def test_greedy_search_screens_upgrades_and_full_tests_only_qualified_candidates(self) -> None:
        scenarios = [{"id": f"S{index}"} for index in range(20)]
        calls: list[tuple[dict[str, str], int]] = []
        progress_messages: list[str] = []
        persisted_trial_counts: list[int] = []
        spent = 0.0

        def evaluate(
            combo: Mapping[str, str],
            subset: Sequence[Mapping[str, object]],
        ) -> EvaluationMetrics:
            nonlocal spent
            calls.append((dict(combo), len(subset)))
            spent += len(subset) * 0.001
            quality = {
                "d0": 0.4,
                "d1": 0.9,
            }.get(combo["draft"], 0.65 if combo["understand"] == "u1" else 0.55)
            return EvaluationMetrics(
                quality=quality,
                accuracy=quality,
                hallucination_rate=0.0,
                cost_per_answer_usd=0.01 if combo["draft"] == "d1" else 0.005,
                p50_ms=100,
                p95_ms=150,
                scenarios_run=len(subset),
            )

        outcome = greedy_search(
            {
                "understand": ["u0", "u1"],
                "draft": ["d0", "d1"],
                "verify": ["v0", "v1"],
            },
            scenarios,
            min_quality=0.8,
            evaluator=evaluate,
            search_spent=lambda: spent,
            blended_prices={"u0": 0, "u1": 1, "d0": 0, "d1": 2, "v0": 0, "v1": 1},
            progress=progress_messages.append,
            on_trial=lambda trials: persisted_trial_counts.append(len(trials)),
        )

        self.assertTrue(outcome.passed)
        self.assertEqual(outcome.selected_models["draft"], "d1")
        self.assertEqual([size for _, size in calls], [6, 6, 6, 20, 6])
        self.assertEqual(len(outcome.trials), 4)
        self.assertEqual(persisted_trial_counts, [1, 2, 3, 4])
        self.assertEqual(sum(bool(trial["passed"]) for trial in outcome.trials), 1)
        self.assertEqual(
            sum("screening" in message for message in progress_messages),
            4,
        )
        self.assertTrue(
            any("screen passed; evaluating all 20 scenarios" in message for message in progress_messages)
        )

    def test_budget_exhaustion_returns_best_effort_and_marks_the_trial(self) -> None:
        scenarios = [{"id": f"S{index}"} for index in range(20)]
        outcome = greedy_search(
            {
                "understand": ["u0"],
                "draft": ["d0"],
                "verify": ["v0"],
            },
            scenarios,
            min_quality=0.8,
            evaluator=lambda combo, subset: EvaluationMetrics(
                quality=0.5,
                accuracy=0.5,
                hallucination_rate=0,
                cost_per_answer_usd=0.01,
                p50_ms=20,
                p95_ms=30,
                scenarios_run=2,
                budget_exhausted=True,
            ),
            search_spent=lambda: 0.5,
        )

        self.assertFalse(outcome.passed)
        self.assertTrue(outcome.budget_exhausted)
        self.assertEqual(outcome.metrics.quality, 0.5)
        self.assertEqual(outcome.trials[0]["passed"], False)
        self.assertEqual(outcome.trials[0]["scenarios_run"], 2)

    def test_candidate_failure_is_recorded_and_search_continues(self) -> None:
        scenarios = [{"id": f"S{index}"} for index in range(6)]
        calls: list[int] = []

        def evaluate(
            combo: Mapping[str, str],
            subset: Sequence[Mapping[str, object]],
        ) -> EvaluationMetrics:
            calls.append(len(subset))
            if combo["draft"] == "bad":
                return EvaluationMetrics(
                    quality=0.0,
                    accuracy=0.0,
                    hallucination_rate=0.0,
                    cost_per_answer_usd=0.01,
                    p50_ms=10,
                    p95_ms=10,
                    scenarios_run=0,
                    failure="S0: PipelineOutputError: invalid draft JSON",
                )
            return EvaluationMetrics(
                quality=0.9,
                accuracy=0.9,
                hallucination_rate=0.0,
                cost_per_answer_usd=0.02,
                p50_ms=10,
                p95_ms=10,
                scenarios_run=len(subset),
            )

        outcome = greedy_search(
            {
                "understand": ["u0"],
                "draft": ["bad", "good"],
                "verify": ["v0"],
            },
            scenarios,
            min_quality=0.8,
            evaluator=evaluate,
            search_spent=lambda: sum(calls) * 0.001,
        )

        self.assertTrue(outcome.passed)
        self.assertEqual(outcome.selected_models["draft"], "good")
        self.assertEqual(calls, [6, 6])
        self.assertIn("invalid draft JSON", outcome.trials[0]["failure_reason"])

    def test_evaluator_turns_pipeline_errors_into_failed_trial_metrics(self) -> None:
        class FakeBackend:
            config = GatewayConfig(
                models={},
                routes={
                    "understand": ["u0"],
                    "draft": ["d0"],
                    "verify": ["v0"],
                },
                budget_usd=1,
                retries=0,
                backoff_seconds=0,
                max_backoff_seconds=1,
            )
            cost_meter = CostMeter(1)

            def close(self) -> None:
                pass

            def complete(
                self,
                step: str,
                messages: Sequence[Mapping[str, str]],
                *,
                max_tokens: int = 1024,
                temperature: float = 0.0,
                request_cost_meter: CostMeter | None = None,
            ) -> Completion:
                raise AssertionError("The fake pipeline should fail before an LLM call")

        class FailingPipeline:
            scenarios: list[str] = []

            def run(
                self,
                scenario: str,
                *,
                max_cost_usd: float | None = None,
            ) -> dict[str, object]:
                self.scenarios.append(scenario)
                raise PipelineOutputError("draft output remained invalid after JSON repair")

        failing_pipeline = FailingPipeline()
        gateway = CachedLLMGateway(FakeBackend())
        evaluator = _make_evaluator(
            failing_pipeline,
            gateway,
            pages=[],
            candidates={
                "understand": ["u0"],
                "draft": ["d0"],
                "verify": ["v0"],
            },
            budget_usd=1,
        )

        metrics = evaluator(
            {"understand": "u0", "draft": "d0", "verify": "v0"},
            [
                {"id": "S01", "scenario": "First scenario is long enough."},
                {"id": "S02", "scenario": "Second scenario is long enough."},
            ],
        )

        self.assertFalse(metrics.budget_exhausted)
        self.assertEqual(metrics.scenarios_run, 2)
        self.assertEqual(failing_pipeline.scenarios, [
            "First scenario is long enough.",
            "Second scenario is long enough.",
        ])
        self.assertIn("S01: PipelineOutputError", metrics.failure or "")
        self.assertIn("S02: PipelineOutputError", metrics.failure or "")
        self.assertEqual(metrics.unknown_cost_requests, 2)

    def test_exact_step_responses_are_cached_and_still_count_toward_request_cap(self) -> None:
        class FakeGateway:
            def __init__(self) -> None:
                self.config = GatewayConfig(
                    models={},
                    routes={"understand": ["model-a"]},
                    budget_usd=1,
                    retries=0,
                    backoff_seconds=0,
                    max_backoff_seconds=1,
                )
                self.cost_meter = CostMeter(1)
                self.calls = 0

            def complete(
                self,
                step: str,
                messages: Sequence[Mapping[str, str]],
                *,
                max_tokens: int = 1024,
                temperature: float = 0.0,
                request_cost_meter: CostMeter | None = None,
            ) -> Completion:
                self.calls += 1
                if request_cost_meter is not None:
                    reservation = request_cost_meter.reserve(0.001)
                    request_cost_meter.settle(reservation, 0.001)
                return Completion("{}", "model-a", 5, 2, 0.001)

            def close(self) -> None:
                pass

        base = FakeGateway()
        gateway = CachedLLMGateway(base)
        request_meter = CostMeter(1)
        messages = [{"role": "user", "content": "scenario"}]
        first = gateway.complete(
            "understand",
            messages,
            request_cost_meter=request_meter,
        )
        second = gateway.complete(
            "understand",
            messages,
            request_cost_meter=request_meter,
        )

        self.assertEqual(base.calls, 1)
        self.assertEqual(first, second)
        self.assertAlmostEqual(request_meter.spent_usd, 0.002)

    def test_exact_responses_persist_across_optimizer_processes(self) -> None:
        class FakeGateway:
            def __init__(self) -> None:
                self.config = GatewayConfig(
                    models={},
                    routes={"understand": ["model-a"]},
                    budget_usd=1,
                    retries=0,
                    backoff_seconds=0,
                    max_backoff_seconds=1,
                )
                self.cost_meter = CostMeter(1)
                self.calls = 0

            def complete(
                self,
                step: str,
                messages: Sequence[Mapping[str, str]],
                *,
                max_tokens: int = 1024,
                temperature: float = 0.0,
                request_cost_meter: CostMeter | None = None,
            ) -> Completion:
                self.calls += 1
                return Completion("{}", "model-a", 5, 2, 0.001)

            def close(self) -> None:
                pass

        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "optimizer-cache.sqlite3"
            first_backend = FakeGateway()
            first_gateway = CachedLLMGateway(
                first_backend,
                cache_path=cache_path,
            )
            expected = first_gateway.complete(
                "understand",
                [{"role": "user", "content": "scenario"}],
            )
            first_gateway.close()

            second_backend = FakeGateway()
            second_gateway = CachedLLMGateway(
                second_backend,
                cache_path=cache_path,
            )
            cached = second_gateway.complete(
                "understand",
                [{"role": "user", "content": "scenario"}],
            )
            second_gateway.close()

        self.assertEqual(cached, expected)
        self.assertEqual(first_backend.calls, 1)
        self.assertEqual(second_backend.calls, 0)

    def test_selected_yaml_and_csv_capture_the_outcome(self) -> None:
        metrics = EvaluationMetrics(
            quality=0.85,
            accuracy=0.9,
            hallucination_rate=0.05,
            cost_per_answer_usd=0.02,
            p50_ms=100,
            p95_ms=150,
            scenarios_run=20,
            unknown_cost_requests=0,
        )
        outcome = SearchOutcome(
            selected_models={"understand": "u0", "draft": "d1", "verify": "v0"},
            metrics=metrics,
            passed=True,
            budget_exhausted=False,
            search_cost_usd=0.5,
            trials=[
                {
                    "understand": "u0",
                    "draft": "d1",
                    "verify": "v0",
                    "quality": 0.85,
                    "accuracy": 0.9,
                    "hallucination_rate": 0.05,
                    "cost_per_answer_usd": 0.02,
                    "p50_ms": 100,
                    "p95_ms": 150,
                    "scenarios_run": 20,
                    "unknown_cost_requests": 0,
                    "search_cost_usd": 0.5,
                    "passed": True,
                }
            ],
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            selected_path = root / "config" / "selected.yaml"
            report_path = root / "reports" / "optimize.csv"
            candidates = {
                "understand": ["u0", "u1"],
                "draft": ["d0", "d1"],
                "verify": ["v0", "v1"],
            }
            write_selected(
                selected_path,
                outcome,
                candidates,
                min_quality=0.8,
                budget_usd=1,
            )
            write_report(report_path, outcome.trials)

            selected_text = selected_path.read_text(encoding="utf-8")
            report_text = report_path.read_text(encoding="utf-8")

        self.assertIn("min_quality: 0.8", selected_text)
        self.assertIn("draft: d1", selected_text)
        self.assertIn("quality_formula: accuracy * (1 - hallucination_rate)", selected_text)
        self.assertIn(
            "understand,draft,verify,quality,accuracy,hallucination_rate,"
            "cost_per_answer_usd,p50_ms,p95_ms,scenarios_run,unknown_cost_requests,"
            "search_cost_usd,passed,failure_reason",
            report_text,
        )
        self.assertIn("u0,d1,v0,0.85,0.9,0.05,0.02,100,150,20,0,0.5,True,", report_text)


if __name__ == "__main__":
    unittest.main()
