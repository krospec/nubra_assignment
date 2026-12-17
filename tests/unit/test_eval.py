from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from typing import Any

from eval.run import write_report
from eval.scoring import (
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

    def test_expected_points_require_content_and_a_nearby_expected_citation(self) -> None:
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
        pages = [{"document": "source.pdf", "page": 2, "text": "Unique client-specific API key."}]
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
        self.assertEqual(result["hallucination_rate"], 1.0)

        response["plan"][0]["citations"][0]["page"] = 2
        result = score_scenario(scenario, response, pages, latency_ms=20)
        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["hallucination_rate"], 0.0)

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
        self.assertEqual(result["p50_latency_ms"], 20)
        self.assertEqual(result["p95_latency_ms"], 29)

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
        }
        summary = {
            "accuracy": 1.0,
            "coverage": 1.0,
            "hallucination_rate": 0.0,
            "average_cost_usd": 0.01,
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
