from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from llm.pipeline import quote_exists

VALID_SECTIONS = {"plan", "not_allowed", "open_questions"}
TOKEN_RE = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)
POSSESSIVE_RE = re.compile(r"['’]s\b")
SEPARATOR_RE = re.compile(r"[-–—/]+")
SUPPORT_STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "in",
    "into",
    "is",
    "it",
    "must",
    "of",
    "on",
    "or",
    "shall",
    "should",
    "the",
    "their",
    "this",
    "to",
    "under",
    "using",
    "with",
}
NEGATION_TERMS = {"cannot", "never", "no", "not", "prohibited", "forbidden", "without"}


def _normalize_text(text: str) -> str:
    cleaned = POSSESSIVE_RE.sub("", text.casefold())
    cleaned = SEPARATOR_RE.sub(" ", cleaned)
    return " ".join(TOKEN_RE.findall(cleaned))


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
        citation_matches = point.get("citation_matches", groups)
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
            or not isinstance(citation_matches, list)
            or not citation_matches
            or any(
                not isinstance(group, list)
                or not group
                or any(not isinstance(term, str) or not term for term in group)
                for group in citation_matches
            )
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
    supersession_path = path.resolve().parents[1] / "supersession.yaml"
    document_status: dict[str, str] = {}
    if supersession_path.is_file():
        supersession = yaml.safe_load(supersession_path.read_text(encoding="utf-8"))
        documents = supersession.get("documents") if isinstance(supersession, dict) else None
        if not isinstance(documents, dict):
            raise ValueError(f"Invalid document metadata in {supersession_path}")
        document_status = {
            str(document): str(metadata["status"])
            for document, metadata in documents.items()
            if isinstance(metadata, dict) and isinstance(metadata.get("status"), str)
        }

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
        if page["document"] in document_status:
            page["document_status"] = document_status[page["document"]]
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
        raw = f"{item.get('step', '')} {item.get('why', '')}"
    elif section == "not_allowed":
        raw = f"{item.get('what', '')} {item.get('alternative', '')}"
    else:
        raw = f"{item.get('question', '')} {item.get('why_unclear', '')}"
    return _normalize_text(raw)


def _matching_items(
    point: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    matched = []
    for item in candidates:
        if not isinstance(item, Mapping):
            continue
        text = _item_text(point["section"], item)
        if all(
            any(_normalize_text(term) in text for term in alternatives)
            for alternatives in point["matches"]
        ):
            matched.append(item)
    return matched


def _citation_quote_valid(
    citation: Mapping[str, Any],
    pages: Sequence[Mapping[str, Any]],
) -> bool:
    document = citation.get("document")
    page_number = citation.get("page")
    quote = citation.get("quote")
    if not isinstance(document, str) or not isinstance(quote, str) or not quote.strip():
        return False
    if page_number is not None and (
        not isinstance(page_number, int) or isinstance(page_number, bool)
    ):
        return False
    same_document = [
        page
        for page in pages
        if page["document"] == document
        and (page.get("page") == page_number if page_number is not None else page.get("page") is None)
        and page.get("status") != "uncertain"
        and page.get("document_status") not in {"superseded", "uncertain"}
    ]
    return any(quote_exists(quote, page["text"]) for page in same_document)


def _normalize_support_text(text: str) -> str:
    return _normalize_text(text)


def _citation_support_groups(point: Mapping[str, Any]) -> Sequence[Sequence[str]]:
    return point.get("citation_matches", point["matches"])


def _citations_support_point(
    point: Mapping[str, Any],
    citations: Sequence[Mapping[str, Any]],
    pages: Sequence[Mapping[str, Any]],
) -> bool:
    valid_quotes = []
    for citation in citations:
        if (
            not isinstance(citation, Mapping)
            or not _citation_quote_valid(citation, pages)
        ):
            continue
        quote = citation.get("quote")
        if isinstance(quote, str):
            valid_quotes.append(quote)
    if not valid_quotes:
        return False
    normalized_quotes = [_normalize_support_text(quote) for quote in valid_quotes]
    return all(
        any(
            _normalize_support_text(alternative) in quote
            for alternative in alternatives
            for quote in normalized_quotes
        )
        for alternatives in _citation_support_groups(point)
    )


def _content_terms(text: str) -> set[str]:
    return {
        token.rstrip("s")
        for token in _normalize_text(text).split()
        if token not in SUPPORT_STOP_WORDS and len(token) > 2
    }


def _claim_has_citation_support(
    section: str,
    item: Mapping[str, Any],
    points: Sequence[Mapping[str, Any]],
    pages: Sequence[Mapping[str, Any]],
) -> bool:
    actual_citations = [
        citation
        for citation in item.get("citations", [])
        if isinstance(citation, dict)
    ]
    valid_quotes = [
        str(citation["quote"])
        for citation in actual_citations
        if _citation_quote_valid(citation, pages)
    ]
    if not valid_quotes:
        return False

    matched_points = [
        point
        for point in points
        if point["section"] == section and _matching_items(point, [item])
    ]
    if matched_points and any(
        _citations_support_point(point, actual_citations, pages)
        for point in matched_points
    ):
        return True

    primary_text = str(item.get("step" if section == "plan" else "what", ""))
    combined_text = " ".join(
        str(item.get(field, ""))
        for field in (("step", "why") if section == "plan" else ("what", "alternative"))
    )
    candidate_texts = [primary_text, combined_text] if primary_text.strip() else [combined_text]
    combined_quote_terms = _content_terms(" ".join(valid_quotes))
    combined_quote_negative = bool(combined_quote_terms & NEGATION_TERMS)

    for text in candidate_texts:
        claim_terms = _content_terms(text)
        if len(claim_terms) < 3:
            continue
        claim_is_negative = bool(claim_terms & NEGATION_TERMS)
        shared = len(claim_terms & combined_quote_terms)
        overlap = shared / len(claim_terms)
        polarity_ok = True if section == "not_allowed" else (claim_is_negative == combined_quote_negative)
        if overlap >= 0.50 and shared >= 2 and polarity_ok:
            return True
    return False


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
        matched_items = _matching_items(point, response[point["section"]])
        if not matched_items:
            continue
        text_covered += 1
        if point["section"] == "open_questions" or any(
            _citations_support_point(
                point,
                item.get("citations", [])
                if isinstance(item.get("citations", []), list)
                else [],
                pages,
            )
            for item in matched_items
        ):
            points_correct += 1

    all_text = " ".join(
        _item_text(section, item)
        for section in required_sections
        for item in response[section]
        if isinstance(item, dict)
    )
    violations = sum(
        _normalize_text(phrase) in all_text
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
        not _claim_has_citation_support(
            section,
            claim,
            points,
            pages,
        )
        for section in ("plan", "not_allowed")
        for claim in response[section]
        if isinstance(claim, dict)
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


def summarize(results: Sequence[Mapping[str, Any]]) -> dict[str, float | int | None]:
    if not results:
        raise ValueError("No evaluation results to summarize")
    claims = sum(int(result["claims"]) for result in results)
    hallucinated = sum(int(result["hallucinated_claims"]) for result in results)
    latencies = [float(result["latency_ms"]) for result in results]
    known_costs = [
        float(cost)
        for result in results
        if isinstance((cost := result.get("cost_usd")), (int, float))
        and not isinstance(cost, bool)
        and math.isfinite(cost)
        and cost >= 0
    ]
    return {
        "accuracy": sum(float(result["accuracy"]) for result in results) / len(results),
        "coverage": sum(float(result["coverage"]) for result in results) / len(results),
        "hallucination_rate": hallucinated / claims if claims else 0.0,
        "average_cost_usd": (
            sum(known_costs) / len(known_costs) if known_costs else None
        ),
        "known_cost_requests": len(known_costs),
        "unknown_cost_requests": len(results) - len(known_costs),
        "p50_latency_ms": percentile(latencies, 50),
        "p95_latency_ms": percentile(latencies, 95),
    }