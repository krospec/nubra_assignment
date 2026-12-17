from __future__ import annotations

import argparse
import csv
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx

from eval.run import main, run_evaluation, write_report
from eval.scoring import (
    _citation_quote_valid,
    load_pages,
    load_scenarios,
    percentile,
    score_scenario,
    summarize,
    validate_expected_citations,
)

ROOT = Path(__file__).resolve().parents[2]


class EvaluationTests(unittest.TestCase):
    def test_scenario_set_has_required_coverage_and_real_citation_locators(self) -> None:
        scenarios = load_scenarios(ROOT / "eval" / "scenarios.jsonl")
        pages = load_pages(ROOT / "data" / "index" / "clean_pages.jsonl")
        validate_expected_citations(scenarios, pages)

        self.assertGreaterEqual(len(scenarios), 20)
        self.assertGreaterEqual(
            sum("not_allowed" in scenario["category"] for scenario in scenarios),
            3,
        )
        self.assertGreaterEqual(
            sum("unsettled" in scenario["category"] for scenario in scenarios),
            3,
        )
        self.assertGreaterEqual(
            sum(bool({"amended", "replaced"} & set(scenario["category"])) for scenario in scenarios),
            2,
        )

    def test_expected_points_accept_valid_alternative_citations_on_other_pages(self) -> None:
        scenario = {
            "id": "test",
            "category": ["plan"],
            "must_include": [
                {
                    "point": "Unique API keys are required.",
                    "section": "plan",
                    "matches": [["unique"], ["client-specific"]],
                    "citations": [{"document": "source.pdf", "page": 2}],
                }
            ],
            "must_not_include": [],
        }
        pages = [
            {"document": "source.pdf", "page": 2, "text": "Old wording."},
            {
                "document": "source.pdf",
                "page": 3,
                "text": "Unique client-specific API key.",
            },
        ]
        response: dict[str, Any] = {
            "plan": [
                {
                    "step": "Issue a unique client-specific API key.",
                    "why": "Each client needs an individual key.",
                    "citations": [
                        {
                            "document": "source.pdf",
                            "page": 3,
                            "quote": "Unique client-specific API key",
                        }
                    ],
                }
            ],
            "not_allowed": [],
            "open_questions": [],
            "usage": {"cost_usd": 0.001},
        }
        result = score_scenario(scenario, response, pages, latency_ms=20)

        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["coverage"], 1.0)
        self.assertEqual(result["hallucination_rate"], 0.0)

    def test_scoring_uses_any_matching_item_with_a_supported_citation(self) -> None:
        scenario = {
            "id": "test",
            "category": ["plan"],
            "must_include": [
                {
                    "point": "Unique API keys are required.",
                    "section": "plan",
                    "matches": [["unique"], ["client-specific"]],
                    "citation_matches": [["unique"], ["client-specific"]],
                    "citations": [{"document": "source.pdf", "page": 1}],
                }
            ],
            "must_not_include": [],
        }
        pages = [
            {
                "document": "source.pdf",
                "page": 1,
                "text": "Issue a unique client-specific API key for each client.",
            }
        ]
        response = {
            "plan": [
                {
                    "step": "Issue a unique client-specific API key.",
                    "why": "Each client needs an individual key.",
                    "citations": [
                        {
                            "document": "source.pdf",
                            "page": 1,
                            "quote": "Invented unsupported quote.",
                        }
                    ],
                },
                {
                    "step": "Issue a unique client-specific API key.",
                    "why": "Each client needs an individual key.",
                    "citations": [
                        {
                            "document": "source.pdf",
                            "page": 1,
                            "quote": "Issue a unique client-specific API key for each client.",
                        }
                    ],
                },
            ],
            "not_allowed": [],
            "open_questions": [],
            "usage": {"cost_usd": 0.001},
        }

        result = score_scenario(scenario, response, pages, latency_ms=20)

        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["hallucination_rate"], 0.5)

    def test_valid_but_irrelevant_quote_does_not_support_a_claim(self) -> None:
        scenario = {
            "id": "test",
            "category": ["plan"],
            "must_include": [
                {
                    "point": "API access requires OAuth and two-factor authentication.",
                    "section": "plan",
                    "matches": [["OAuth"], ["two-factor", "two factor"]],
                    "citation_matches": [["OAuth"], ["two factor"]],
                    "citations": [{"document": "source.pdf", "page": 1}],
                }
            ],
            "must_not_include": [],
        }
        pages = [
            {
                "document": "source.pdf",
                "page": 1,
                "text": (
                    "Access only through a unique client API key. "
                    "OAuth authentication and two factor authentication are required."
                ),
            }
        ]
        response = {
            "plan": [
                {
                    "step": "Require OAuth and two-factor authentication.",
                    "why": "The API must use the specified authentication.",
                    "citations": [
                        {
                            "document": "source.pdf",
                            "page": 1,
                            "quote": "Access only through a unique client API key.",
                        }
                    ],
                }
            ],
            "not_allowed": [],
            "open_questions": [],
            "usage": {"cost_usd": 0.001},
        }

        result = score_scenario(scenario, response, pages, latency_ms=20)

        self.assertEqual(result["coverage"], 1.0)
        self.assertEqual(result["accuracy"], 0.0)
        self.assertEqual(result["hallucination_rate"], 1.0)

        response["plan"][0]["citations"][0]["quote"] = (
            "OAuth authentication and two factor authentication are required."
        )
        result = score_scenario(scenario, response, pages, latency_ms=20)
        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["hallucination_rate"], 0.0)

    def test_quotes_from_superseded_sources_cannot_support_a_claim(self) -> None:
        citation = {
            "document": "old.pdf",
            "page": 1,
            "quote": "A unique client API key is required.",
        }
        pages = [
            {
                "document": "old.pdf",
                "page": 1,
                "text": citation["quote"],
                "document_status": "superseded",
            }
        ]

        self.assertFalse(_citation_quote_valid(citation, pages))

    def test_quotes_from_uncertain_pages_cannot_support_a_claim(self) -> None:
        citation = {
            "document": "current.pdf",
            "page": 1,
            "quote": "A unique client API key is required.",
        }
        pages = [
            {
                "document": "current.pdf",
                "page": 1,
                "text": citation["quote"],
                "status": "uncertain",
                "document_status": "current",
            }
        ]

        self.assertFalse(_citation_quote_valid(citation, pages))

    def test_near_match_that_adds_negation_is_not_a_valid_citation(self) -> None:
        citation = {
            "document": "current.pdf",
            "page": 1,
            "quote": "API access may not be provided through a unique vendor-client key.",
        }
        pages = [
            {
                "document": "current.pdf",
                "page": 1,
                "text": "API access may be provided through a unique vendor-client key.",
                "extraction": "text",
                "status": "current",
                "document_status": "current",
            }
        ]

        self.assertFalse(_citation_quote_valid(citation, pages))

    def test_assignment_examples_have_complete_source_verified_answers(self) -> None:
        examples_path = ROOT / "eval" / "example_answers.json"
        examples = json.loads(examples_path.read_text(encoding="utf-8"))["examples"]
        pages = load_pages(ROOT / "data" / "index" / "clean_pages.jsonl")

        self.assertEqual([example["id"] for example in examples], ["EX01", "EX02", "EX03"])
        for example in examples:
            answer = example["reference_answer"]
            self.assertTrue(answer["plan"])
            self.assertIn("not_allowed", answer)
            self.assertIn("open_questions", answer)
            for section in ("plan", "not_allowed"):
                for item in answer[section]:
                    self.assertTrue(item["citations"])
                    for citation in item["citations"]:
                        self.assertLessEqual(len(citation["quote"].split()), 30)
                        self.assertTrue(
                            _citation_quote_valid(citation, pages),
                            f"{example['id']} has an unverified citation: {citation}",
                        )

    def test_runtime_prompts_do_not_contain_evaluation_scenarios_or_citation_rubrics(self) -> None:
        scenarios = load_scenarios(ROOT / "eval" / "scenarios.jsonl")
        prompts = [
            path.read_text(encoding="utf-8")
            for path in (ROOT / "llm" / "prompts").glob("*.txt")
            if not path.name.endswith("_original.txt")
        ]
        prompt_text = "\n".join(prompts).casefold()

        for scenario in scenarios:
            self.assertNotIn(scenario["scenario"].casefold(), prompt_text)
            self.assertNotIn(scenario["id"].casefold(), prompt_text)
            for point in scenario["must_include"]:
                for citation in point["citations"]:
                    self.assertNotIn(citation["document"].casefold(), prompt_text)

    def test_accuracy_penalizes_forbidden_claim_and_rejects_missing_point(self) -> None:
        scenario = {
            "id": "test",
            "category": ["plan"],
            "must_include": [
                {
                    "point": "Required action.",
                    "section": "plan",
                    "matches": [["register"]],
                    "citations": [],
                },
                {
                    "point": "Another required action.",
                    "section": "plan",
                    "matches": [["submit"]],
                    "citations": [],
                },
            ],
            "must_not_include": ["registration is unnecessary"],
        }
        response = {
            "plan": [
                {
                    "step": "Register the algo.",
                    "why": "Registration is unnecessary.",
                    "citations": [],
                }
            ],
            "not_allowed": [],
            "open_questions": [],
            "usage": {"cost_usd": 0.0},
        }
        result = score_scenario(scenario, response, [], latency_ms=1)

        self.assertEqual(result["points_covered"], 1)
        self.assertEqual(result["accuracy"], 0.0)
        self.assertEqual(result["must_not_violations"], 1)
        self.assertEqual(result["hallucination_rate"], 1.0)

    def test_percentiles_and_summary_use_interpolated_latency_values(self) -> None:
        self.assertEqual(percentile([1, 2, 3, 4], 50), 2.5)
        self.assertEqual(percentile([1, 2, 3, 4], 95), 3.85)
        result = summarize(
            [
                {
                    "accuracy": 1.0,
                    "coverage": 0.5,
                    "claims": 2,
                    "hallucinated_claims": 1,
                    "cost_usd": 0.02,
                    "latency_ms": 10,
                },
                {
                    "accuracy": 0.5,
                    "coverage": 1.0,
                    "claims": 1,
                    "hallucinated_claims": 0,
                    "cost_usd": 0.04,
                    "latency_ms": 30,
                },
            ]
        )

        self.assertEqual(result["accuracy"], 0.75)
        self.assertEqual(result["coverage"], 0.75)
        self.assertEqual(result["hallucination_rate"], 1 / 3)
        self.assertEqual(result["average_cost_usd"], 0.03)
        self.assertEqual(result["known_cost_requests"], 2)
        self.assertEqual(result["unknown_cost_requests"], 0)
        self.assertEqual(result["p50_latency_ms"], 20)
        self.assertEqual(result["p95_latency_ms"], 29)

    def test_summary_counts_failed_costs_and_keeps_unknown_costs_unknown(self) -> None:
        result = summarize(
            [
                {
                    "accuracy": 1.0,
                    "coverage": 1.0,
                    "claims": 0,
                    "hallucinated_claims": 0,
                    "cost_usd": 0.02,
                    "latency_ms": 10,
                    "scenario_status": "completed",
                },
                {
                    "accuracy": 0.0,
                    "coverage": 0.0,
                    "claims": 0,
                    "hallucinated_claims": 0,
                    "cost_usd": 0.04,
                    "latency_ms": 20,
                    "scenario_status": "failed",
                },
                {
                    "accuracy": 0.0,
                    "coverage": 0.0,
                    "claims": 0,
                    "hallucinated_claims": 0,
                    "cost_usd": None,
                    "latency_ms": 30,
                    "scenario_status": "failed",
                },
            ]
        )

        self.assertEqual(result["average_cost_usd"], 0.03)
        self.assertEqual(result["known_cost_requests"], 2)
        self.assertEqual(result["unknown_cost_requests"], 1)

    def test_main_writes_partial_report_with_error_cost_and_unknown_network_cost(self) -> None:
        class FakeClient:
            response: httpx.Response | None = None
            failure: httpx.RequestError | None = None

            def __enter__(self) -> FakeClient:
                return self

            def __exit__(self, *_: object) -> None:
                return None

            def post(self, *_: object, **__: object) -> httpx.Response:
                if self.failure is not None:
                    raise self.failure
                if self.response is None:
                    raise AssertionError("A response or request failure is required")
                return self.response

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "reports" / "partial.csv"
            args = argparse.Namespace(
                base_url="http://planner.test",
                scenarios=ROOT / "eval" / "scenarios.jsonl",
                pages=ROOT / "data" / "index" / "clean_pages.jsonl",
                output=output_path,
                timeout=1.0,
                max_scenarios=1,
            )
            failed_response_client = FakeClient()
            failed_response_client.response = httpx.Response(
                504,
                json={
                    "error": {
                        "type": "upstream_timeout",
                        "message": "provider timed out",
                    }
                },
                headers={"X-Request-Cost-USD": "0.0075"},
            )
            with (
                patch("eval.run._arguments", return_value=args),
                patch("eval.run.httpx.Client", return_value=failed_response_client),
            ):
                exit_code = main()

            with output_path.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(exit_code, 1)
            self.assertEqual(rows[0]["scenario_status"], "failed")
            self.assertEqual(rows[0]["error_type"], "upstream_timeout")
            self.assertEqual(rows[0]["cost_usd"], "0.0075")
            self.assertEqual(rows[-1]["average_cost_usd"], "0.0075")

            network_failure_client = FakeClient()
            network_failure_client.failure = httpx.ConnectError(
                "connection refused",
                request=httpx.Request("POST", "http://planner.test/v1/plan"),
            )
            args.output = Path(directory) / "reports" / "network.csv"
            with (
                patch("eval.run._arguments", return_value=args),
                patch("eval.run.httpx.Client", return_value=network_failure_client),
            ):
                exit_code = main()

            with args.output.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(exit_code, 1)
            self.assertEqual(rows[0]["error_type"], "api_unreachable")
            self.assertEqual(rows[0]["cost_usd"], "")
            self.assertEqual(rows[-1]["average_cost_usd"], "")
            self.assertEqual(rows[-1]["unknown_cost_requests"], "1")

    def test_evaluator_continues_after_a_scenario_failure(self) -> None:
        class FakeClient:
            def __init__(self) -> None:
                self.calls = 0

            def __enter__(self) -> FakeClient:
                return self

            def __exit__(self, *_: object) -> None:
                return None

            def post(self, *_: object, **__: object) -> httpx.Response:
                self.calls += 1
                if self.calls == 1:
                    return httpx.Response(
                        503,
                        json={
                            "error": {
                                "type": "upstream_error",
                                "message": "provider unavailable",
                            }
                        },
                    )
                return httpx.Response(
                    200,
                    json={
                        "plan": [],
                        "not_allowed": [],
                        "open_questions": [],
                        "usage": {"cost_usd": 0.0},
                    },
                )

        args = argparse.Namespace(
            base_url="http://planner.test",
            scenarios=ROOT / "eval" / "scenarios.jsonl",
            pages=ROOT / "data" / "index" / "clean_pages.jsonl",
            output=Path("unused.csv"),
            timeout=1.0,
            max_scenarios=2,
        )
        fake_client = FakeClient()
        with patch("eval.run.httpx.Client", return_value=fake_client):
            results, summary = run_evaluation(args)

        self.assertEqual(fake_client.calls, 2)
        self.assertEqual(
            [result["scenario_status"] for result in results],
            ["failed", "completed"],
        )
        self.assertEqual(summary["unknown_cost_requests"], 1)

    def test_report_contains_per_scenario_rows_and_aggregate_row(self) -> None:
        result = {
            "scenario_id": "S01",
            "category": "plan",
            "accuracy": 1.0,
            "coverage": 1.0,
            "hallucination_rate": 0.0,
            "cost_usd": 0.01,
            "latency_ms": 100.0,
            "points_correct": 2,
            "points_covered": 2,
            "points_total": 2,
            "must_not_violations": 0,
            "claims": 1,
            "hallucinated_claims": 0,
            "scenario_status": "completed",
            "error_type": "",
            "error_message": "",
        }
        summary = {
            "accuracy": 1.0,
            "coverage": 1.0,
            "hallucination_rate": 0.0,
            "average_cost_usd": 0.01,
            "known_cost_requests": 1,
            "unknown_cost_requests": 0,
            "p50_latency_ms": 100.0,
            "p95_latency_ms": 100.0,
        }
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "reports" / "eval.csv"
            write_report(output_path, [result], summary)
            with output_path.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))

        self.assertEqual([row["scenario_id"] for row in rows], ["S01", "__summary__"])
        self.assertEqual(rows[-1]["average_cost_usd"], "0.01")
        self.assertEqual(rows[-1]["p95_latency_ms"], "100.0")


if __name__ == "__main__":
    unittest.main()
