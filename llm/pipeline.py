from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence, TypeVar

import yaml
from rapidfuzz import fuzz

from ingest.search import HybridSearch, reciprocal_rank_fusion
from llm.gateway import Completion, CostMeter, LLMGateway


class PipelineError(RuntimeError):
    request_cost_usd: float | None = None


class PipelineOutputError(PipelineError):
    pass


@dataclass(frozen=True)
class PipelineSettings:
    top_k: int
    candidate_k: int
    max_queries: int
    per_request_cap_usd: float
    understand_max_tokens: int
    draft_max_tokens: int
    verify_max_tokens: int
    json_repair_attempts: int
    max_quote_words: int
    quote_similarity_threshold: float


class Searcher(Protocol):
    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        candidate_k: int = 40,
    ) -> list[dict[str, Any]]: ...


T = TypeVar("T")
JSONValidator = Callable[[dict[str, Any]], T]

WORD_RE = re.compile(r"\b[\w'-]+\b", re.UNICODE)
SPACE_RE = re.compile(r"\s+")
NEGATION_RE = re.compile(r"\b(?:cannot|forbidden|never|no|not|prohibited|without)\b")
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
FENCED_JSON_RE = re.compile(r"```(?:json)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)
PUNCT_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
    }
)


def _parse_json_response(text: str) -> Any:
    stripped = THINK_RE.sub("", text).strip()
    lines = stripped.splitlines()
    if (
        len(lines) >= 3
        and lines[0].strip().casefold() in {"```", "```json"}
        and lines[-1].strip() == "```"
    ):
        stripped = "\n".join(lines[1:-1]).strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        fenced = FENCED_JSON_RE.search(stripped)
        if fenced is not None:
            return json.loads(fenced.group(1).strip())
        raise


def load_settings(path: Path) -> PipelineSettings:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise PipelineError("Pipeline configuration must be a YAML mapping")
    retrieval = raw.get("retrieval")
    budgets = raw.get("budgets")
    generation = raw.get("generation")
    if (
        not isinstance(retrieval, dict)
        or not isinstance(budgets, dict)
        or not isinstance(generation, dict)
    ):
        raise PipelineError(
            "Pipeline configuration requires retrieval, budgets, and generation"
        )

    integer_fields = {
        "top_k": (retrieval, "top_k"),
        "candidate_k": (retrieval, "candidate_k"),
        "max_queries": (retrieval, "max_queries"),
        "understand_max_tokens": (generation, "understand_max_tokens"),
        "draft_max_tokens": (generation, "draft_max_tokens"),
        "verify_max_tokens": (generation, "verify_max_tokens"),
        "json_repair_attempts": (generation, "json_repair_attempts"),
        "max_quote_words": (generation, "max_quote_words"),
    }
    values: dict[str, int] = {}
    for name, (section, key) in integer_fields.items():
        value = section.get(key)
        minimum = 0 if name == "json_repair_attempts" else 1
        if not isinstance(value, int) or value < minimum:
            raise PipelineError(f"pipeline {key} must be an integer >= {minimum}")
        values[name] = value
    if values["max_queries"] > 6:
        raise PipelineError("pipeline max_queries must not exceed 6")

    request_cap = budgets.get("per_request_cap_usd")
    if (
        not isinstance(request_cap, (int, float))
        or not math.isfinite(request_cap)
        or request_cap <= 0
    ):
        raise PipelineError("per_request_cap_usd must be a finite positive number")
    threshold = generation.get("quote_similarity_threshold")
    if (
        not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise PipelineError("quote_similarity_threshold must be between 0 and 1")
    return PipelineSettings(
        **values,
        per_request_cap_usd=float(request_cap),
        quote_similarity_threshold=float(threshold),
    )


def quote_exists(
    quote: str,
    page_text: str,
    threshold: float = 0.9,
) -> bool:
    normalized_quote = (
        SPACE_RE.sub(" ", quote.translate(PUNCT_TRANSLATION)).casefold().strip()
    )
    normalized_text = (
        SPACE_RE.sub(" ", page_text.translate(PUNCT_TRANSLATION)).casefold().strip()
    )
    if not normalized_quote or not normalized_text:
        return False
    if normalized_quote in normalized_text:
        return True
    if len(WORD_RE.findall(normalized_quote)) < 4 or len(normalized_quote) < 20:
        return False
    alignment = fuzz.partial_ratio_alignment(normalized_quote, normalized_text)
    if alignment is None or alignment.score < threshold * 100:
        return False
    matched_text = normalized_text[alignment.dest_start : alignment.dest_end]
    return NEGATION_RE.findall(normalized_quote) == NEGATION_RE.findall(matched_text)


class PageCitationVerifier:
    def __init__(self, page_records: Sequence[Mapping[str, Any]], threshold: float) -> None:
        self.threshold = threshold
        self.by_document: dict[str, list[Mapping[str, Any]]] = {}
        self.by_locator: dict[tuple[str, int | None, int | None], Mapping[str, Any]] = {}
        for record in page_records:
            document = record.get("document")
            text = record.get("text")
            if not isinstance(document, str) or not isinstance(text, str):
                raise PipelineError("Page records require document and text fields")
            page = record.get("page")
            block = record.get("block")
            if page is not None and not isinstance(page, int):
                raise PipelineError(f"Invalid page number in {document}")
            if block is not None and not isinstance(block, int):
                raise PipelineError(f"Invalid block number in {document}")
            self.by_document.setdefault(document, []).append(record)
            self.by_locator[(document, page, block)] = record

    @staticmethod
    def _is_eligible_record(record: Mapping[str, Any]) -> bool:
        status = record.get("status")
        return status is None or status == "current"

    def locate_quote(
        self,
        document: str,
        page: int | None,
        block: int | None,
        quote: str,
    ) -> tuple[bool, int | None]:
        record = self.by_locator.get((document, page, block))
        if (
            record is not None
            and self._is_eligible_record(record)
            and quote_exists(quote, str(record["text"]), self.threshold)
        ):
            return True, page
        for candidate in self.by_document.get(document, []):
            if not self._is_eligible_record(candidate):
                continue
            candidate_page = candidate.get("page")
            if quote_exists(quote, str(candidate["text"]), self.threshold):
                return True, candidate_page
        return False, None


class CompliancePipeline:
    def __init__(
        self,
        gateway: LLMGateway,
        searcher: Searcher,
        page_records: Sequence[Mapping[str, Any]],
        *,
        settings_path: Path | None = None,
    ) -> None:
        project_root = Path(__file__).resolve().parents[1]
        self.gateway = gateway
        self.searcher = searcher
        self.settings = load_settings(
            settings_path or project_root / "config" / "pipeline.yaml"
        )
        self.citation_verifier = PageCitationVerifier(
            page_records,
            self.settings.quote_similarity_threshold,
        )
        prompt_directory = Path(__file__).with_name("prompts")
        self.prompts = {
            name: (prompt_directory / f"{name}.txt").read_text(encoding="utf-8")
            for name in ("understand", "draft", "verify")
        }

    @classmethod
    def from_project(
        cls,
        gateway: LLMGateway,
        *,
        index_directory: Path,
        search_config_path: Path,
        settings_path: Path | None = None,
    ) -> CompliancePipeline:
        searcher = HybridSearch(
            index_directory,
            search_config_path,
            use_reranker=False,
            allowed_statuses={"current"},
        )
        pages_path = index_directory / "clean_pages.jsonl"
        page_records = [
            json.loads(line)
            for line in pages_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        chunks_path = index_directory / "chunks.jsonl"
        locator_statuses: dict[tuple[Any, Any, Any], set[str]] = {}
        page_statuses: dict[tuple[Any, Any], set[str]] = {}
        if chunks_path.exists():
            for line in chunks_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                chunk = json.loads(line)
                status = chunk.get("status")
                if isinstance(status, str):
                    doc = chunk.get("document")
                    page = chunk.get("page")
                    block = chunk.get("block")
                    locator_statuses.setdefault((doc, page, block), set()).add(status)
                    page_statuses.setdefault((doc, page), set()).add(status)
        for record in page_records:
            if record.get("status") == "unclassified":
                doc = record.get("document")
                page = record.get("page")
                block = record.get("block")
                statuses = locator_statuses.get((doc, page, block))
                if not statuses and page is not None:
                    statuses = page_statuses.get((doc, page))
                if not statuses:
                    continue
                if "current" in statuses:
                    record["status"] = "current"
                elif len(statuses) == 1:
                    record["status"] = next(iter(statuses))
                elif "superseded" in statuses:
                    record["status"] = "superseded"
        return cls(
            gateway,
            searcher,
            page_records,
            settings_path=settings_path,
        )

    def run(
        self,
        scenario: str,
        *,
        max_cost_usd: float | None = None,
    ) -> dict[str, Any]:
        if not isinstance(scenario, str) or not 10 <= len(scenario.strip()) <= 5000:
            raise ValueError("scenario must contain between 10 and 5000 characters")
        if max_cost_usd is not None and (
            not math.isfinite(max_cost_usd) or max_cost_usd <= 0
        ):
            raise ValueError("max_cost_usd must be a finite positive number")

        effective_cap = (
            min(max_cost_usd, self.settings.per_request_cap_usd)
            if max_cost_usd is not None
            else self.settings.per_request_cap_usd
        )
        request_meter = CostMeter(effective_cap)
        try:
            return self._run_validated(
                scenario.strip(),
                request_meter=request_meter,
            )
        except Exception as error:
            setattr(
                error,
                "request_cost_usd",
                request_meter.spent_usd if request_meter is not None else None,
            )
            raise

    def _run_validated(
        self,
        scenario: str,
        *,
        request_meter: CostMeter | None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        completions: list[tuple[str, Completion]] = []
        understanding, calls = self._call_json(
            "understand",
            [
                {
                    "role": "system",
                    "content": self.prompts["understand"].replace(
                        "{{MAX_QUERIES}}", str(self.settings.max_queries)
                    ),
                },
                {"role": "user", "content": scenario.strip()},
            ],
            max_tokens=self.settings.understand_max_tokens,
            validator=self._validate_understanding,
            request_meter=request_meter,
        )
        completions.extend(("understand", call) for call in calls)

        sources = self._retrieve([scenario.strip(), *understanding["search_queries"]])
        if not sources:
            answer = {
                "plan": [],
                "not_allowed": [],
                "open_questions": [
                    {
                        "question": scenario.strip(),
                        "why_unclear": "No relevant current source passages were found.",
                    }
                ],
            }
        else:
            source_by_id = {source["source_id"]: source for source in sources}
            sources_text = self._format_sources(sources)
            draft_prompt = self.prompts["draft"].replace(
                "{{MAX_QUOTE_WORDS}}", str(self.settings.max_quote_words)
            )
            draft, calls = self._call_json(
                "draft",
                [
                    {"role": "system", "content": draft_prompt},
                    {
                        "role": "user",
                        "content": (
                            f"Scenario:\n{scenario.strip()}\n\n"
                            f"Current source excerpts:\n{sources_text}"
                        ),
                    },
                ],
                max_tokens=self.settings.draft_max_tokens,
                validator=self._validate_draft,
                request_meter=request_meter,
            )
            completions.extend(("draft", call) for call in calls)
            answer, calls = self._verify_and_assemble(
                draft,
                source_by_id,
                request_meter=request_meter,
            )
            completions.extend(("verify", call) for call in calls)

        if not any(answer.values()):
            answer["open_questions"].append(
                {
                    "question": scenario.strip(),
                    "why_unclear": (
                        "Verification found no supported plan or restriction in the "
                        "current source passages."
                    ),
                }
            )

        models_by_step: dict[str, str] = {}
        for step, completion in completions:
            models_by_step[step] = completion.model
        usage = {
            "cost_usd": round(
                request_meter.spent_usd
                if request_meter is not None
                else sum(call.cost_usd for _, call in completions),
                8,
            ),
            "input_tokens": sum(call.input_tokens for _, call in completions),
            "output_tokens": sum(call.output_tokens for _, call in completions),
            "latency_ms": round((time.perf_counter() - started) * 1000),
            "models": [
                {"step": step, "model": model}
                for step, model in models_by_step.items()
            ],
        }
        return {
            "plan": answer["plan"],
            "not_allowed": answer["not_allowed"],
            "open_questions": answer["open_questions"],
            "usage": usage,
        }

    def _call_json(
        self,
        step: str,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        validator: JSONValidator[T],
        request_meter: CostMeter | None,
    ) -> tuple[T, list[Completion]]:
        completions: list[Completion] = []
        attempts = self.settings.json_repair_attempts + 1
        current_messages = messages
        last_error: PipelineOutputError | None = None
        for attempt in range(attempts):
            completion = self.gateway.complete(
                step,
                current_messages,
                max_tokens=max_tokens,
                request_cost_meter=request_meter,
            )
            completions.append(completion)
            try:
                parsed = _parse_json_response(completion.text)
                if not isinstance(parsed, dict):
                    raise PipelineOutputError("response must be a JSON object")
                return validator(parsed), completions
            except json.JSONDecodeError:
                last_error = PipelineOutputError("response is not valid JSON")
            except PipelineOutputError as error:
                last_error = error
            if attempt + 1 < attempts:
                current_messages = [
                    *messages,
                    {"role": "assistant", "content": completion.text},
                    {
                        "role": "user",
                        "content": (
                            "Return corrected JSON only. Fix this validation issue: "
                            f"{last_error}"
                        ),
                    },
                ]
        raise PipelineOutputError(
            f"{step} output remained invalid after JSON repair"
        ) from last_error

    def _validate_understanding(self, value: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key in ("actors", "activities", "registrations", "search_queries"):
            field = value.get(key)
            if not isinstance(field, list) or any(
                not isinstance(item, str) or not item.strip() for item in field
            ):
                raise PipelineOutputError(f"{key} must be a list of non-empty strings")
            result[key] = [item.strip() for item in field]
        queries = result["search_queries"]
        if not queries:
            raise PipelineOutputError(
                "search_queries must contain at least one query"
            )
        result["search_queries"] = queries[: self.settings.max_queries]
        return result

    @staticmethod
    def _validate_draft(value: dict[str, Any]) -> dict[str, Any]:
        plan = value.get("plan")
        not_allowed = value.get("not_allowed")
        open_questions = value.get("open_questions")
        if not isinstance(plan, list) or not isinstance(not_allowed, list):
            raise PipelineOutputError("plan and not_allowed must be arrays")
        if not isinstance(open_questions, list):
            raise PipelineOutputError("open_questions must be an array")
        for section, entries, text_fields in (
            ("plan", plan, ("step", "why")),
            ("not_allowed", not_allowed, ("what", "alternative")),
        ):
            for entry in entries:
                if not isinstance(entry, dict) or any(
                    not isinstance(entry.get(field), str) or not entry[field].strip()
                    for field in text_fields
                ):
                    raise PipelineOutputError(f"each {section} item has invalid text fields")
                citations = entry.get("citations")
                if not isinstance(citations, list):
                    raise PipelineOutputError(f"each {section} item requires citations")
                for citation in citations:
                    if not isinstance(citation, dict):
                        raise PipelineOutputError("citations must be JSON objects")
                    if not isinstance(citation.get("source_id"), str):
                        raise PipelineOutputError("citations require a source_id")
                    if not isinstance(citation.get("quote"), str):
                        raise PipelineOutputError("citations require a quote")
        for question in open_questions:
            if (
                not isinstance(question, dict)
                or not isinstance(question.get("question"), str)
                or not isinstance(question.get("why_unclear"), str)
            ):
                raise PipelineOutputError("open_questions items require question and why_unclear")
        return {
            "plan": plan,
            "not_allowed": not_allowed,
            "open_questions": open_questions,
        }

    @staticmethod
    def _validate_verification(value: dict[str, Any]) -> dict[str, dict[str, Any]]:
        results = value.get("results")
        if not isinstance(results, list):
            raise PipelineOutputError("verification results must be an array")
        validated: dict[str, dict[str, Any]] = {}
        for item in results:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("id"), str)
                or not isinstance(item.get("supported"), bool)
                or not isinstance(item.get("reason"), str)
            ):
                raise PipelineOutputError("each verification result requires id, supported, reason")
            if item["id"] in validated:
                raise PipelineOutputError("verification result ids must be unique")
            validated[item["id"]] = item
        return validated

    def _retrieve(self, queries: Sequence[str]) -> list[dict[str, Any]]:
        deduped_queries: list[str] = []
        seen: set[str] = set()
        for query in queries:
            cleaned = " ".join(query.split())
            key = cleaned.casefold()
            if cleaned and key not in seen:
                seen.add(key)
                deduped_queries.append(cleaned)
        if not deduped_queries:
            return []

        if hasattr(self.searcher, "search_batch"):
            query_results = self.searcher.search_batch(  # type: ignore[attr-defined]
                deduped_queries,
                top_k=self.settings.candidate_k,
                candidate_k=self.settings.candidate_k,
            )
        else:
            query_results = [
                self.searcher.search(
                    query,
                    top_k=self.settings.candidate_k,
                    candidate_k=self.settings.candidate_k,
                )
                for query in deduped_queries
            ]

        rankings: list[list[str]] = []
        sources_by_id: dict[str, dict[str, Any]] = {}
        for hits in query_results:
            eligible_hits = [
                hit for hit in hits if hit.get("status") == "current"
            ]
            rankings.append([str(hit["chunk_id"]) for hit in eligible_hits])
            for hit in eligible_hits:
                sources_by_id[str(hit["chunk_id"])] = hit
        scores = reciprocal_rank_fusion(rankings)

        def weighted_score(chunk_id: str) -> float:
            rank = int(sources_by_id[chunk_id].get("authority_rank", 3))
            return scores[chunk_id] * (1.0 + 0.03 * (3 - min(max(rank, 1), 3)))

        ordered_ids = sorted(
            scores,
            key=lambda chunk_id: (-scores[chunk_id], chunk_id),
        )[: self.settings.top_k]
        return [
            {"source_id": f"S{index}", **sources_by_id[chunk_id]}
            for index, chunk_id in enumerate(ordered_ids, start=1)
        ]

    @staticmethod
    def _format_sources(sources: Sequence[Mapping[str, Any]]) -> str:
        records = []
        for source in sources:
            records.append(
                {
                    "source_id": source["source_id"],
                    "document": source["document"],
                    "page": source.get("page"),
                    "block": source.get("block"),
                    "clause": source.get("clause"),
                    "issuer": source.get("issuer"),
                    "authority": source.get("authority"),
                    "authority_rank": source.get("authority_rank"),
                    "date": source.get("date"),
                    "status": str(source.get("status", "unknown")).upper(),
                    "quality_flags": source.get("quality_flags", []),
                    "text": source["text"],
                }
            )
        return json.dumps(records, ensure_ascii=False, indent=2)

    def _verify_and_assemble(
        self,
        draft: dict[str, Any],
        source_by_id: Mapping[str, Mapping[str, Any]],
        *,
        request_meter: CostMeter | None,
    ) -> tuple[dict[str, Any], list[Completion]]:
        answer: dict[str, Any] = {
            "plan": [],
            "not_allowed": [],
            "open_questions": [
                {
                    "question": item["question"],
                    "why_unclear": item["why_unclear"],
                }
                for item in draft["open_questions"]
            ],
        }
        claims: list[dict[str, Any]] = []
        for section, entries, text_field in (
            ("plan", draft["plan"], "step"),
            ("not_allowed", draft["not_allowed"], "what"),
        ):
            for entry in entries:
                claim_text = entry[text_field].strip()
                citations: list[dict[str, Any]] = []
                for citation in entry["citations"]:
                    source = source_by_id.get(citation["source_id"])
                    quote = " ".join(citation["quote"].split())
                    if (
                        source is None
                        or source.get("status") != "current"
                        or not quote
                    ):
                        continue
                    quote_words = list(WORD_RE.finditer(quote))
                    if len(quote_words) > self.settings.max_quote_words:
                        quote = quote[
                            : quote_words[self.settings.max_quote_words - 1].end()
                        ]
                    document = str(source["document"])
                    page = source.get("page")
                    block = source.get("block")
                    found, verified_page = self.citation_verifier.locate_quote(
                        document,
                        page,
                        block,
                        quote,
                    )
                    if found:
                        citations.append(
                            {
                                "document": document,
                                "page": verified_page,
                                "quote": quote,
                            }
                        )
                if not citations:
                    answer["open_questions"].append(
                        {
                            "question": claim_text,
                            "why_unclear": (
                                "The draft did not provide a verifiable citation from "
                                "an eligible current source."
                            ),
                        }
                    )
                    continue
                claim_id = f"C{len(claims) + 1}"
                claims.append(
                    {
                        "id": claim_id,
                        "section": section,
                        "claim": claim_text,
                        "citations": citations,
                        "entry": entry,
                        "text_field": text_field,
                    }
                )

        if not claims:
            return answer, []
        verify_prompt = self.prompts["verify"]
        verification_input = {
            "claims": [
                {
                    "id": claim["id"],
                    "section": claim["section"],
                    "claim": claim["claim"],
                    **(
                        {"why": claim["entry"]["why"].strip()}
                        if claim["section"] == "plan"
                        else {"alternative": claim["entry"]["alternative"].strip()}
                    ),
                    "citations": claim["citations"],
                }
                for claim in claims
            ]
        }

        expected_ids = {claim["id"] for claim in claims}

        def validate_complete_results(
            value: dict[str, Any],
        ) -> dict[str, dict[str, Any]]:
            validated = self._validate_verification(value)
            if set(validated) != expected_ids:
                raise PipelineOutputError(
                    "verification results must contain exactly one judgment per claim"
                )
            return validated

        results, calls = self._call_json(
            "verify",
            [
                {"role": "system", "content": verify_prompt},
                {
                    "role": "user",
                    "content": json.dumps(verification_input, ensure_ascii=False),
                },
            ],
            max_tokens=self.settings.verify_max_tokens,
            validator=validate_complete_results,
            request_meter=request_meter,
        )
        for claim in claims:
            result = results[claim["id"]]
            if not result["supported"]:
                answer["open_questions"].append(
                    {
                        "question": claim["claim"],
                        "why_unclear": result["reason"].strip()
                        or "The verifier could not confirm the claim.",
                    }
                )
                continue
            citations = claim["citations"]
            entry = claim["entry"]
            if claim["section"] == "plan":
                answer["plan"].append(
                    {
                        "step": entry["step"].strip(),
                        "why": entry["why"].strip(),
                        "citations": citations,
                    }
                )
            else:
                answer["not_allowed"].append(
                    {
                        "what": entry["what"].strip(),
                        "alternative": entry["alternative"].strip(),
                        "citations": citations,
                    }
                )
        return answer, calls