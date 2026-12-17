#!/usr/bin/env python3
"""
Load test for 25 concurrent requests to verify:
1. System handles 25 parallel requests internally
2. Gateway correctly queues/retries when model rate limits hit
3. Budget is respected
4. Responses complete within reasonable time
"""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import httpx

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

SCENARIOS = [
    "A retail client wants to run Python strategies through a broker API using a static IP and share the same registered algo with family.",
    "An RA offers a hidden-logic strategy through an algo provider that wants to deploy it through several brokers.",
    "A fintech with no exchange empanelment wants to place retail users' orders through one shared broker API key.",
    "One algo provider wants to host black-box algos belonging to several third-party research analysts.",
    "A broker proposes issuing static IP access to ordinary retail users who do not develop their own algos.",
    "A retail algorithm submits market orders, and the broker is relying on an older trading-software circular.",
    "A tech-savvy client wants to let a friend use the client's registered retail algo.",
    "A research analyst asks whether client-call recordings are mandatory for communications with institutional-investor clients.",
    "An operations team needs to determine which consolidated NSE trading-software circular is current.",
    "A retail investor trades through an empanelled vendor's platform and asks whose static IP is needed.",
    "A broker asks when the retail-algo framework becomes applicable to every stock broker.",
    "An exchange-empanelment applicant has not yet completed ISO 27001 certification and asks whether it can proceed.",
    "A retail client used an LLM to write strategy code and asks if that makes them a tech-savvy investor eligible for static IP.",
    "An Indian retail client asks whether these rules permit an algorithm to trade crypto assets on an overseas exchange.",
    "A tech-savvy individual retail client asks whether they must attend monthly mock trading sessions for their algo.",
    "A broker wants to internally cross-match orders from two of its Internet-based trading clients rather than send them to the market.",
    "A broker is designing authentication for retail algo access through its API.",
    "A broker is registering an in-house white-box retail algo and wants to know which supporting documents to prepare.",
    "A provider changes the decision logic of an already registered algo and asks whether it can keep using the existing registration.",
    "A broker and an algo provider plan to share subscription charges and brokerage collected from clients.",
    "A fintech asks how Indian income-tax rules apply to brokerage and subscription revenue from retail algo services.",
    "A broker wants to provide API access to retail clients using OAuth and 2FA.",
    "A fintech wants to offer white-box algo strategies to retail clients through multiple brokers.",
    "A broker wants to let retail clients use their own Python strategies through the broker's API.",
    "An algo provider wants to host strategies for multiple RAs on its platform.",
]


def percentile(values: Sequence[float], percentile_value: float) -> float:
    if not values:
        raise ValueError("Cannot calculate a percentile from no values")
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile_value / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _extract_cost(response: httpx.Response, payload: Any = None) -> float | None:
    header = response.headers.get("x-request-cost-usd")
    if header is not None:
        try:
            cost = float(header)
        except ValueError:
            cost = -1.0
        if math.isfinite(cost) and cost >= 0:
            return cost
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


def _extract_error(response: httpx.Response, payload: Any = None) -> str:
    if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
        err = payload["error"]
        err_type = err.get("type", "api_error")
        err_msg = err.get("message", "")
        return f"HTTP {response.status_code} ({err_type}): {err_msg}"
    snippet = " ".join(response.text.split())[:160]
    suffix = f": {snippet}" if snippet else ""
    return f"HTTP {response.status_code}{suffix}"


async def make_request(
    client: httpx.AsyncClient,
    scenario: str,
    request_id: int,
    *,
    base_url: str = "http://127.0.0.1:8000",
    timeout: float = 240.0,
    max_cost_usd: float = 0.10,
) -> dict[str, Any]:
    """Make a single request and return timing/result info."""
    start = time.perf_counter()
    url = base_url.rstrip("/") + "/v1/plan"
    try:
        response = await client.post(
            url,
            json={"scenario": scenario, "max_cost_usd": max_cost_usd},
            timeout=timeout,
        )
        latency_ms = (time.perf_counter() - start) * 1000
        try:
            payload: Any = response.json()
        except ValueError:
            payload = None
        cost_usd = _extract_cost(response, payload)
        if response.status_code == 200 and isinstance(payload, dict):
            return {
                "request_id": request_id,
                "status_code": response.status_code,
                "latency_ms": latency_ms,
                "success": True,
                "cost_usd": cost_usd,
            }
        error_msg = (
            "HTTP 200 returned invalid JSON"
            if response.status_code == 200
            else _extract_error(response, payload)
        )
        return {
            "request_id": request_id,
            "status_code": response.status_code,
            "latency_ms": latency_ms,
            "success": False,
            "error": error_msg,
            "cost_usd": cost_usd,
        }
    except Exception as exc:
        latency_ms = (time.perf_counter() - start) * 1000
        detail = str(exc).strip()
        error_text = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
        return {
            "request_id": request_id,
            "status_code": 0,
            "latency_ms": latency_ms,
            "success": False,
            "error": error_text,
            "cost_usd": None,
        }


async def run_load_test(
    num_requests: int = 25,
    *,
    base_url: str = "http://127.0.0.1:8000",
    timeout: float = 240.0,
    max_cost_usd: float = 0.10,
) -> dict[str, Any]:
    """Run concurrent requests and rely on gateway limiters to queue provider calls."""
    if num_requests <= 0:
        raise ValueError("num_requests must be positive")
    print(f"Starting load test with {num_requests} concurrent requests against {base_url}...")

    test_scenarios = (SCENARIOS * ((num_requests // len(SCENARIOS)) + 1))[:num_requests]
    limits = httpx.Limits(
        max_connections=max(50, num_requests + 10),
        max_keepalive_connections=max(25, num_requests),
    )
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        tasks = [
            make_request(
                client,
                scenario,
                i,
                base_url=base_url,
                timeout=timeout,
                max_cost_usd=max_cost_usd,
            )
            for i, scenario in enumerate(test_scenarios)
        ]

        start = time.perf_counter()
        results = await asyncio.gather(*tasks)
        total_time = time.perf_counter() - start

    successful = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]
    latencies = [r["latency_ms"] for r in results]
    costs = [r["cost_usd"] for r in results if r["cost_usd"] is not None]
    costs_complete = len(costs) == num_requests
    status_counts = dict(sorted(Counter(r["status_code"] for r in results).items()))

    return {
        "total_requests": num_requests,
        "successful": len(successful),
        "failed": len(failed),
        "success_rate": len(successful) / num_requests * 100.0,
        "status_counts": status_counts,
        "total_time_sec": total_time,
        "p50_latency_ms": percentile(latencies, 50),
        "p95_latency_ms": percentile(latencies, 95),
        "p99_latency_ms": percentile(latencies, 99),
        "avg_latency_ms": sum(latencies) / len(latencies),
        "max_latency_ms": max(latencies),
        "total_cost_usd": sum(costs) if costs_complete else None,
        "known_cost_usd": sum(costs),
        "known_cost_requests": len(costs),
        "avg_cost_usd": sum(costs) / len(costs) if costs_complete else None,
        "cost_data_complete": costs_complete,
        "failed_details": failed,
    }


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Concurrent load test for Nubra Compliance Planner.")
    parser.add_argument(
        "--base-url",
        default=os.getenv("API_BASE_URL", "http://127.0.0.1:8000"),
        help="API root URL (default: API_BASE_URL or http://127.0.0.1:8000)",
    )
    parser.add_argument("--requests", type=int, default=25, help="Concurrent request count")
    parser.add_argument("--timeout", type=float, default=240.0, help="Per-request timeout in seconds")
    parser.add_argument("--max-cost-usd", type=float, default=0.10, help="Per-request cost cap")
    parser.add_argument("--budget-usd", type=float, default=5.0, help="Total load-test budget cap")
    args = parser.parse_args()
    if args.requests <= 0:
        parser.error("--requests must be positive")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    if not math.isfinite(args.max_cost_usd) or args.max_cost_usd <= 0:
        parser.error("--max-cost-usd must be finite and positive")
    if not math.isfinite(args.budget_usd) or args.budget_usd <= 0:
        parser.error("--budget-usd must be finite and positive")
    return args


def main() -> int:
    """Run load test and print results."""
    args = _arguments()
    health_url = args.base_url.rstrip("/") + "/health"
    try:
        resp = httpx.get(health_url, timeout=5.0)
        if resp.status_code != 200:
            print(f"ERROR: Server health check failed (HTTP {resp.status_code})")
            return 1
    except Exception as exc:
        print(f"ERROR: Cannot reach server at {health_url}: {type(exc).__name__}: {exc}")
        return 1

    print("Server is healthy. Starting concurrent requests...")

    results = asyncio.run(
        run_load_test(
            args.requests,
            base_url=args.base_url,
            timeout=args.timeout,
            max_cost_usd=args.max_cost_usd,
        )
    )

    print("\n" + "=" * 60)
    print(f"LOAD TEST RESULTS ({results['total_requests']} concurrent requests)")
    print("=" * 60)
    print(f"Total Requests:     {results['total_requests']}")
    print(f"Successful:         {results['successful']}")
    print(f"Failed:             {results['failed']}")
    print(f"Success Rate:       {results['success_rate']:.1f}%")
    print(f"Status Codes:       {results['status_counts']}")
    print(f"Total Time:         {results['total_time_sec']:.2f} sec")
    print("")
    print(f"Latency (p50):      {results['p50_latency_ms']:.0f} ms")
    print(f"Latency (p95):      {results['p95_latency_ms']:.0f} ms")
    print(f"Latency (p99):      {results['p99_latency_ms']:.0f} ms")
    print(f"Avg Latency:        {results['avg_latency_ms']:.0f} ms")
    print(f"Max Latency:        {results['max_latency_ms']:.0f} ms")
    print("")
    if results["cost_data_complete"]:
        print(f"Total Cost:         ${results['total_cost_usd']:.6f}")
        print(f"Avg Cost/Request:   ${results['avg_cost_usd']:.6f}")
    else:
        print(
            "Total Cost:         partial "
            f"(${results['known_cost_usd']:.6f} across "
            f"{results['known_cost_requests']}/{results['total_requests']} requests)"
        )

    if results["failed_details"]:
        print("\nFailed Requests:")
        for failure in results["failed_details"]:
            print(
                f"  Req {failure['request_id']}: "
                f"{failure.get('error', 'HTTP ' + str(failure['status_code']))}"
            )

    print("\n" + "=" * 60)
    print("CRITERIA CHECK:")
    all_pass = True

    if results["success_rate"] == 100.0:
        print("PASS: all requests completed")
    else:
        print(f"FAIL: not all requests completed ({results['success_rate']:.1f}%)")
        all_pass = False

    if results["p95_latency_ms"] <= 180000:
        print("PASS: p95 latency <= 3 minutes")
    else:
        print(f"FAIL: p95 latency > 3 minutes ({results['p95_latency_ms']:.0f} ms)")
        all_pass = False

    if results["total_cost_usd"] is None:
        print("UNVERIFIED: request spend is unavailable for one or more failed requests")
        all_pass = False
    elif results["total_cost_usd"] <= args.budget_usd:
        print(f"PASS: Total cost within budget (${args.budget_usd:.2f})")
    else:
        print(
            f"FAIL: Total cost exceeds budget "
            f"(${results['total_cost_usd']:.4f} > ${args.budget_usd:.2f})"
        )
        all_pass = False

    if all_pass:
        print("\nALL LOAD TEST CRITERIA PASSED")
        return 0
    print("\nSOME CRITERIA FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())