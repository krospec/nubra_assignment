from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from llm.pipeline import quote_exists

VALID_SECTIONS = {"plan", "not_allowed", "open_questions"}


def load_scenarios(path: Path) -> list[dict[str, Any]]:
    scenarios: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            scenario = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid scenario JSON on line {line_number}") from error
        _validate_scenario(scenario, line_number)
        scenario_id = scenario["id"]
        if scenario_id in seen_ids:
            raise ValueError(f"Duplicate evaluation scenario id: {scenario_id}")
        seen_ids.add(scenario_id)
        scenarios.append(scenario)

    if len(scenarios) < 20:
        raise ValueError(f"Evaluation set requires at least 20 scenarios; found {len(scenarios)}")
    categories = {
        category
        for scenario in scenarios
        for category in scenario["category"]
    }
    for category, minimum in (
        ("not_allowed", 3),
        ("unsettled", 3),
    ):
        count = sum(category in scenario["category"] for scenario in scenarios)
        if count < minimum:
            raise ValueError(f"Evaluation set requires at least {minimum} {category} scenarios")
    amended_count = sum(
        bool({"amended", "replaced"} & set(scenario["category"]))
        for scenario in scenarios
    )
    if amended_count < 2:
        raise ValueError("Evaluation set requires at least 2 amended or replaced scenarios")
    if not categories:
        raise ValueError("Evaluation categories must not be empty")
    return scenarios


def _validate_scenario(value: Any, line_number: int) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"Scenario on line {line_number} must be a JSON object")
    required = {"id", "scenario", "category", "must_include", "must_not_include"}
    if not required.issubset(value):
        missing = ", ".join(sorted(required - set(value)))
        raise ValueError(f"Scenario on line {line_number} is missing: {missing}")
    if (
        not isinstance(value["id"], str)
        or not value["id"]
        or not isinstance(value["scenario"], str)
        or not isinstance(value["category"], list)
        or not value["category"]
        or any(not isinstance(item, str) for item in value["category"])
        or not isinstance(value["must_include"], list)
        or not value["must_include"]
        or not isinstance(value["must_not_include"], list)
        or any(not isinstance(item, str) for item in value["must_not_include"])
    ):
        raise ValueError(f"Scenario on line {line_number} has invalid fields")
    for point in value["must_include"]:
        if not isinstance(point, dict) or point.get("section") not in VALID_SECTIONS:
            raise ValueError(f"Scenario on line {line_number} has an invalid expected section")
        groups = point.get("matches")
        citations = point.get("citations")
        if (
            not isinstance(point.get("point"), str)
            or not isinstance(groups, list)
            or not groups
            or any(
                not isinstance(group, list)
                or not group
                or any(not isinstance(term, str) or not term for term in group)
                for group in groups
            )
            or not isinstance(citations, list)
        ):
            raise ValueError(f"Scenario on line {line_number} has an invalid expected point")
        for citation in citations:
            if (
                not isinstance(citation, dict)
                or not isinstance(citation.get("document"), str)
                or citation.get("page") is not None
                and not isinstance(citation.get("page"), int)
            ):
                raise ValueError(f"Scenario on line {line_number} has an invalid citation")
        if point["section"] == "open_questions" and citations:
            raise ValueError(
                f"Scenario on line {line_number} expects citations on an uncitable section"
            )


def load_pages(path: Path) -> list[dict[str, Any]]:
    pages = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            page = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid page-index JSON on line {line_number}") from error
        if (
            not isinstance(page, dict)
            or not isinstance(page.get("document"), str)
            or not isinstance(page.get("text"), str)
        ):
            raise ValueError(f"Invalid page-index record on line {line_number}")
        pages.append(page)
    return pages


def validate_expected_citations(
    scenarios: Sequence[Mapping[str, Any]],
    pages: Sequence[Mapping[str, Any]],
) -> None:
    available = {
        (page["document"], page.get("page"))
        for page in pages
    }
    for scenario in scenarios:
        for point in scenario["must_include"]:
            for citation in point["citations"]:
                locator = (citation["document"], citation.get("page"))
                if locator not in available:
                    raise ValueError(
                        f"{scenario['id']} expects a missing source page: "
                        f"{locator[0]} page {locator[1]}"
                    )


def _item_text(section: str, item: Mapping[str, Any]) -> str:
    if section == "plan":
        return f"{item.get('step', '')} {item.get('why', '')}".casefold()
    if section == "not_allowed":
        return f"{item.get('what', '')} {item.get('alternative', '')}".casefold()
    return f"{item.get('question', '')} {item.get('why_unclear', '')}".casefold()


def _point_matches(
    point: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any] | None:
    for item in candidates:
        text = _item_text(point["section"], item)
        if all(any(term.casefold() in text for term in alternatives) for alternatives in point["matches"]):
            return item
    return None


def _has_expected_citations(
    expected: Sequence[Mapping[str, Any]],
    actual: Sequence[Mapping[str, Any]],
) -> bool:
    if not expected:
        return True
    for requirement in expected:
        found = any(
            citation.get("document") == requirement["document"]
            and (
                citation.get("page") is None
                if requirement.get("page") is None
                else isinstance(citation.get("page"), int)
                and abs(citation["page"] - requirement["page"]) <= 1
            )
            for citation in actual
        )
        if not found:
            return False
    return True


def _citation_quote_valid(
    citation: Mapping[str, Any],
    pages: Sequence[Mapping[str, Any]],
) -> bool:
    document = citation.get("document")
    page_number = citation.get("page")
    quote = citation.get("quote")
    if not isinstance(document, str) or not isinstance(quote, str) or not quote.strip():
        return False
    same_document = [
        page
        for page in pages
        if page["document"] == document
        and (page.get("page") == page_number if page_number is not None else page.get("page") is None)
    ]
    return any(quote_exists(quote, page["text"]) for page in same_document)


def score_scenario(
    scenario: Mapping[str, Any],
    response: Mapping[str, Any],
    pages: Sequence[Mapping[str, Any]],
    *,
    latency_ms: float,
) -> dict[str, Any]:
    required_sections = ("plan", "not_allowed", "open_questions")
    if any(not isinstance(response.get(section), list) for section in required_sections):
        raise ValueError("Plan response is missing one or more result sections")
    usage = response.get("usage")
    if not isinstance(usage, dict):
        raise ValueError("Plan response is missing usage")
    cost = usage.get("cost_usd")
    if not isinstance(cost, (int, float)) or not math.isfinite(cost) or cost < 0:
        raise ValueError("Plan response has invalid usage.cost_usd")

    text_covered = 0
    points_correct = 0
    points = scenario["must_include"]
    for point in points:
        item = _point_matches(point, response[point["section"]])
        if item is None:
            continue
        text_covered += 1
        actual_citations = item.get("citations", [])
        if point["section"] == "open_questions" or _has_expected_citations(
            point["citations"], actual_citations
        ):
            points_correct += 1

    all_text = " ".join(
        _item_text(section, item)
        for section in required_sections
        for item in response[section]
        if isinstance(item, dict)
    )
    violations = sum(
        phrase.casefold() in all_text
        for phrase in scenario["must_not_include"]
    )
    accuracy = max(0.0, (points_correct - violations) / len(points))

    claims = [
        claim
        for section in ("plan", "not_allowed")
        for claim in response[section]
        if isinstance(claim, dict)
    ]
    hallucinated = sum(
        not any(
            isinstance(citation, dict) and _citation_quote_valid(citation, pages)
            for citation in claim.get("citations", [])
        )
        for claim in claims
    )
    return {
        "scenario_id": scenario["id"],
        "category": ",".join(scenario["category"]),
        "accuracy": accuracy,
        "coverage": text_covered / len(points),
        "hallucination_rate": hallucinated / len(claims) if claims else 0.0,
        "cost_usd": float(cost),
        "latency_ms": float(latency_ms),
        "points_correct": points_correct,
        "points_covered": text_covered,
        "points_total": len(points),
        "must_not_violations": violations,
        "claims": len(claims),
        "hallucinated_claims": hallucinated,
    }


def percentile(values: Sequence[float], percentile_value: float) -> float:
    if not values:
        raise ValueError("Cannot calculate a percentile from no values")
    if not 0 <= percentile_value <= 100:
        raise ValueError("Percentile must be between 0 and 100")
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile_value / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def summarize(results: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    if not results:
        raise ValueError("No evaluation results to summarize")
    claims = sum(int(result["claims"]) for result in results)
    hallucinated = sum(int(result["hallucinated_claims"]) for result in results)
    latencies = [float(result["latency_ms"]) for result in results]
    return {
        "accuracy": sum(float(result["accuracy"]) for result in results) / len(results),
        "coverage": sum(float(result["coverage"]) for result in results) / len(results),
        "hallucination_rate": hallucinated / claims if claims else 0.0,
        "average_cost_usd": sum(float(result["cost_usd"]) for result in results) / len(results),
        "p50_latency_ms": percentile(latencies, 50),
        "p95_latency_ms": percentile(latencies, 95),
    }
