from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from eval.scoring import (
        load_pages,
        load_scenarios,
        score_scenario,
        summarize,
        validate_expected_citations,
    )
else:
    from .scoring import (
        load_pages,
        load_scenarios,
        score_scenario,
        summarize,
        validate_expected_citations,
    )


ROOT = Path(__file__).resolve().parents[1]
CSV_FIELDS = (
    "scenario_id",
    "category",
    "accuracy",
    "coverage",
    "hallucination_rate",
    "cost_usd",
    "latency_ms",
    "points_correct",
    "points_covered",
    "points_total",
    "must_not_violations",
    "claims",
    "hallucinated_claims",
    "average_cost_usd",
    "p50_latency_ms",
    "p95_latency_ms",
)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the Nubra Compliance Planner API.")
    parser.add_argument(
        "--base-url",
        default=os.getenv("API_BASE_URL", "http://127.0.0.1:8000"),
        help="API root URL (default: API_BASE_URL or http://127.0.0.1:8000)",
    )
    parser.add_argument(
        "--scenarios",
        type=Path,
        default=ROOT / "eval" / "scenarios.jsonl",
        help="JSONL evaluation scenarios",
    )
    parser.add_argument(
        "--pages",
        type=Path,
        default=ROOT / "data" / "index" / "clean_pages.jsonl",
        help="Cleaned page index used to validate citations",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "eval.csv",
        help="CSV report destination",
    )
    parser.add_argument("--timeout", type=float, default=120.0, help="Request timeout in seconds")
    parser.add_argument("--max-scenarios", type=int, help="Run only the first N scenarios")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    if args.max_scenarios is not None and args.max_scenarios <= 0:
        parser.error("--max-scenarios must be positive")
    return args


def run_evaluation(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, float]]:
    scenarios = load_scenarios(args.scenarios)
    pages = load_pages(args.pages)
    validate_expected_citations(scenarios, pages)
    if args.max_scenarios is not None:
        scenarios = scenarios[: args.max_scenarios]

    results: list[dict[str, Any]] = []
    with httpx.Client(base_url=args.base_url, timeout=args.timeout) as client:
        for index, scenario in enumerate(scenarios, start=1):
            print(
                f"Evaluating {scenario['id']} ({index}/{len(scenarios)})...",
                flush=True,
            )
            started = time.perf_counter()
            try:
                response = client.post("/v1/plan", json={"scenario": scenario["scenario"]})
            except httpx.RequestError as error:
                raise RuntimeError(
                    f"Could not reach the API while evaluating {scenario['id']}: {error}"
                ) from error
            latency_ms = (time.perf_counter() - started) * 1000
            if response.status_code != 200:
                try:
                    error_body = response.json().get("error", {})
                    error_type = error_body.get("type", "api_error")
                    message = error_body.get("message", "The API returned an error")
                except (ValueError, AttributeError):
                    error_type = "api_error"
                    message = f"The API returned HTTP {response.status_code}"
                raise RuntimeError(
                    f"Scenario {scenario['id']} failed: {error_type}: {message}"
                )
            try:
                payload = response.json()
            except ValueError as error:
                raise RuntimeError(
                    f"Scenario {scenario['id']} returned a non-JSON response"
                ) from error
            if not isinstance(payload, dict):
                raise RuntimeError(f"Scenario {scenario['id']} returned an invalid response")
            results.append(
                score_scenario(scenario, payload, pages, latency_ms=latency_ms)
            )
            print(f"Completed {scenario['id']} ({index}/{len(scenarios)})", flush=True)

    return results, summarize(results)


def write_report(
    output_path: Path,
    results: list[dict[str, Any]],
    summary: dict[str, float],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        for result in results:
            writer.writerow(result)
        writer.writerow(
            {
                "scenario_id": "__summary__",
                "accuracy": summary["accuracy"],
                "coverage": summary["coverage"],
                "hallucination_rate": summary["hallucination_rate"],
                "average_cost_usd": summary["average_cost_usd"],
                "p50_latency_ms": summary["p50_latency_ms"],
                "p95_latency_ms": summary["p95_latency_ms"],
            }
        )


def main() -> int:
    args = _arguments()
    try:
        results, summary = run_evaluation(args)
        write_report(args.output, results, summary)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Evaluation failed: {error}", file=sys.stderr)
        return 1
    print(
        "Summary: "
        f"accuracy={summary['accuracy']:.3f}, "
        f"hallucination_rate={summary['hallucination_rate']:.3f}, "
        f"avg_cost=${summary['average_cost_usd']:.6f}, "
        f"p50={summary['p50_latency_ms']:.1f}ms, "
        f"p95={summary['p95_latency_ms']:.1f}ms"
    )
    print(f"Report written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
