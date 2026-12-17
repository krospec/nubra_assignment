from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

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
    "scenario_status",
    "error_type",
    "error_message",
    "average_cost_usd",
    "known_cost_requests",
    "unknown_cost_requests",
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
    parser.add_argument(
        "--save-responses",
        type=Path,
        default=None,
        help="Optional directory to save each raw 200 OK JSON response by scenario id",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="Request timeout in seconds",
    )
    parser.add_argument("--max-scenarios", type=int, help="Run only the first N scenarios")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    if args.max_scenarios is not None and args.max_scenarios <= 0:
        parser.error("--max-scenarios must be positive")
    return args


def _reported_cost(response: httpx.Response, payload: Any = None) -> float | None:
    header = response.headers.get("x-request-cost-usd")
    if header is not None:
        try:
            cost = float(header)
        except ValueError:
            return None
        return cost if math.isfinite(cost) and cost >= 0 else None
    if isinstance(payload, dict):
        usage = payload.get("usage")
        if isinstance(usage, dict):
            cost = usage.get("cost_usd")
            if (
                isinstance(cost, (int, float))
                and not isinstance(cost, bool)
                and math.isfinite(cost)
                and cost >= 0
            ):
                return float(cost)
    return None


def _failure_result(
    scenario: dict[str, Any],
    *,
    error_type: str,
    message: str,
    latency_ms: float,
    cost_usd: float | None,
) -> dict[str, Any]:
    return {
        "scenario_id": scenario["id"],
        "category": ",".join(scenario["category"]),
        "accuracy": 0.0,
        "coverage": 0.0,
        "hallucination_rate": 0.0,
        "cost_usd": cost_usd,
        "latency_ms": float(latency_ms),
        "points_correct": 0,
        "points_covered": 0,
        "points_total": len(scenario["must_include"]),
        "must_not_violations": 0,
        "claims": 0,
        "hallucinated_claims": 0,
        "scenario_status": "failed",
        "error_type": error_type,
        "error_message": message,
    }


def _extract_error(response: httpx.Response) -> tuple[str, str]:
    try:
        raw_body = response.json()
    except ValueError:
        raw_body = None
    if isinstance(raw_body, dict) and isinstance(raw_body.get("error"), dict):
        error_body = raw_body["error"]
        return (
            str(error_body.get("type", "api_error")),
            str(error_body.get("message", "The API returned an error")),
        )
    if isinstance(raw_body, dict) and "detail" in raw_body:
        return "api_error", str(raw_body["detail"])
    snippet = " ".join(response.text.split())[:200]
    suffix = f": {snippet}" if snippet else ""
    return "api_error", f"The API returned HTTP {response.status_code}{suffix}"


def run_evaluation(
    args: argparse.Namespace,
    *,
    on_result: Callable[[list[dict[str, Any]]], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, float | int | None]]:
    scenarios = load_scenarios(args.scenarios)
    pages = load_pages(args.pages)
    validate_expected_citations(scenarios, pages)
    if args.max_scenarios is not None:
        scenarios = scenarios[: args.max_scenarios]

    save_dir: Path | None = getattr(args, "save_responses", None)
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    with httpx.Client(base_url=args.base_url, timeout=args.timeout) as client:
        for index, scenario in enumerate(scenarios, start=1):
            count_before = len(results)
            print(
                f"Evaluating {scenario['id']} ({index}/{len(scenarios)})...",
                flush=True,
            )
            started = time.perf_counter()
            try:
                try:
                    response = client.post("/v1/plan", json={"scenario": scenario["scenario"]})
                except httpx.RequestError as error:
                    latency_ms = (time.perf_counter() - started) * 1000
                    results.append(
                        _failure_result(
                            scenario,
                            error_type="api_unreachable",
                            message=str(error),
                            latency_ms=latency_ms,
                            cost_usd=None,
                        )
                    )
                    print(
                        f"Failed {scenario['id']} ({index}/{len(scenarios)}): "
                        f"api_unreachable: {error}",
                        flush=True,
                    )
                    continue

                latency_ms = (time.perf_counter() - started) * 1000
                if response.status_code != 200:
                    error_type, message = _extract_error(response)
                    results.append(
                        _failure_result(
                            scenario,
                            error_type=error_type,
                            message=message,
                            latency_ms=latency_ms,
                            cost_usd=_reported_cost(response),
                        )
                    )
                    print(
                        f"Failed {scenario['id']} ({index}/{len(scenarios)}): "
                        f"{error_type}: {message}",
                        flush=True,
                    )
                    if error_type == "budget_exceeded":
                        break
                    continue

                try:
                    payload = response.json()
                except ValueError:
                    results.append(
                        _failure_result(
                            scenario,
                            error_type="invalid_response",
                            message="The API returned a non-JSON response",
                            latency_ms=latency_ms,
                            cost_usd=_reported_cost(response),
                        )
                    )
                    print(
                        f"Failed {scenario['id']} ({index}/{len(scenarios)}): "
                        "invalid_response: The API returned a non-JSON response",
                        flush=True,
                    )
                    continue

                if not isinstance(payload, dict):
                    results.append(
                        _failure_result(
                            scenario,
                            error_type="invalid_response",
                            message="The API returned an invalid response",
                            latency_ms=latency_ms,
                            cost_usd=_reported_cost(response, payload),
                        )
                    )
                    print(
                        f"Failed {scenario['id']} ({index}/{len(scenarios)}): "
                        "invalid_response: The API returned an invalid response",
                        flush=True,
                    )
                    continue

                if save_dir is not None:
                    (save_dir / f"{scenario['id']}.json").write_text(
                        json.dumps(payload, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )

                try:
                    result = score_scenario(scenario, payload, pages, latency_ms=latency_ms)
                except ValueError as error:
                    results.append(
                        _failure_result(
                            scenario,
                            error_type="invalid_response",
                            message=str(error),
                            latency_ms=latency_ms,
                            cost_usd=_reported_cost(response, payload),
                        )
                    )
                    print(
                        f"Failed {scenario['id']} ({index}/{len(scenarios)}): "
                        f"invalid_response: {error}",
                        flush=True,
                    )
                    break

                result.update(
                    scenario_status="completed",
                    error_type="",
                    error_message="",
                )
                results.append(result)
                print(
                    f"Completed {scenario['id']} ({index}/{len(scenarios)}): "
                    f"acc={result['accuracy']:.2f} cov={result['coverage']:.2f} "
                    f"hall={result['hallucination_rate']:.2f} "
                    f"cost=${result['cost_usd']:.5f} "
                    f"latency={result['latency_ms']:.0f}ms",
                    flush=True,
                )
            finally:
                if on_result is not None and len(results) > count_before:
                    on_result(results)

    return results, summarize(results)


def write_report(
    output_path: Path,
    results: list[dict[str, Any]],
    summary: dict[str, float | int | None],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            tmp_path = Path(file.name)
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
                    "known_cost_requests": summary["known_cost_requests"],
                    "unknown_cost_requests": summary["unknown_cost_requests"],
                    "p50_latency_ms": summary["p50_latency_ms"],
                    "p95_latency_ms": summary["p95_latency_ms"],
                }
            )
        os.replace(tmp_path, output_path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def main() -> int:
    args = _arguments()
    try:
        results, summary = run_evaluation(
            args,
            on_result=lambda partial: write_report(args.output, partial, summarize(partial)),
        )
        write_report(args.output, results, summary)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Evaluation failed: {error}", file=sys.stderr)
        return 1
    average_cost = summary["average_cost_usd"]
    average_cost_label = (
        f"${average_cost:.6f}"
        if isinstance(average_cost, (int, float))
        else "unknown"
    )
    print(
        "Summary: "
        f"accuracy={summary['accuracy']:.3f}, "
        f"coverage={summary['coverage']:.3f}, "
        f"hallucination_rate={summary['hallucination_rate']:.3f}, "
        f"avg_cost={average_cost_label}, "
        f"p50={summary['p50_latency_ms']:.1f}ms, "
        f"p95={summary['p95_latency_ms']:.1f}ms"
    )
    print(f"Report written to {args.output}")
    failed = next(
        (result for result in results if result["scenario_status"] == "failed"),
        None,
    )
    if failed is not None:
        print(
            f"Evaluation stopped at {failed['scenario_id']}: "
            f"{failed['error_type']}: {failed['error_message']}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())