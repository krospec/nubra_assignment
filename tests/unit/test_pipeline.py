from __future__ import annotations

import json
import unittest
from typing import Any, Mapping, Sequence

from llm.gateway import Completion, CostMeter
from llm.pipeline import CompliancePipeline, PipelineOutputError, quote_exists


class FakeGateway:
    def __init__(self, responses: dict[str, list[str]]) -> None:
        self.responses = {step: list(items) for step, items in responses.items()}
        self.cost_meter = CostMeter(1.0)
        self.calls: list[str] = []
        self.messages: list[tuple[str, list[dict[str, str]]]] = []

    def complete(
        self,
        step: str,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        request_cost_meter: CostMeter | None = None,
    ) -> Completion:
        self.calls.append(step)
        self.messages.append(
            (step, [{"role": message["role"], "content": message["content"]} for message in messages])
        )
        response = self.responses[step].pop(0)
        meters = [self.cost_meter]
        if request_cost_meter is not None:
            meters.append(request_cost_meter)
        for meter in meters:
            reservation = meter.reserve(0.001)
            meter.settle(reservation, 0.001)
        return Completion(response, f"fake-{step}", 10, 5, 0.001)


class FakeSearch:
    def __init__(self, hits: list[dict[str, Any]]) -> None:
        self.hits = hits
        self.queries: list[str] = []

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        candidate_k: int = 40,
    ) -> list[dict[str, Any]]:
        self.queries.append(query)
        return self.hits

    def search_batch(
        self,
        queries: Sequence[str],
        *,
        top_k: int = 10,
        candidate_k: int = 40,
    ) -> list[list[dict[str, Any]]]:
        self.queries.extend(queries)
        return [self.hits for _ in queries]


def understanding_json() -> str:
    return json.dumps(
        {
            "actors": ["broker"],
            "activities": ["API access"],
            "registrations": [],
            "search_queries": ["shared API key rules", "broker API", "client access"],
        }
    )


def draft_json() -> str:
    return json.dumps(
        {
            "plan": [
                {
                    "step": "Issue a unique client API key.",
                    "why": "The broker must identify each vendor and end user.",
                    "citations": [
                        {
                            "source_id": "S1",
                            "quote": "Access only through a unique client API key.",
                        }
                    ],
                }
            ],
            "not_allowed": [
                {
                    "what": "Do not share one API key between clients.",
                    "alternative": "Issue a separate client-specific key.",
                    "citations": [
                        {
                            "source_id": "S1",
                            "quote": "Access only through a unique client API key.",
                        }
                    ],
                }
            ],
            "open_questions": [
                {
                    "question": "Which exchange will approve the algo?",
                    "why_unclear": "The scenario does not identify an exchange.",
                }
            ],
        }
    )


class PipelineTests(unittest.TestCase):
    def make_pipeline(
        self,
        *,
        verify_response: str | None = None,
        hits: list[dict[str, Any]] | None = None,
        understand_response: str | None = None,
    ) -> tuple[CompliancePipeline, FakeGateway, FakeSearch]:
        responses = {
            "understand": [understand_response or understanding_json()],
            "draft": [draft_json()],
            "verify": [
                verify_response
                or json.dumps(
                    {
                        "results": [
                            {"id": "C1", "supported": True, "reason": "Directly stated."},
                            {"id": "C2", "supported": False, "reason": "The quote is insufficient."},
                        ]
                    }
                )
            ],
        }
        gateway = FakeGateway(responses)
        search = FakeSearch(
            hits
            if hits is not None
            else [
                {
                    "chunk_id": "chunk-1",
                    "document": "01_SEBI_Retail-Algo.pdf",
                    "page": 1,
                    "block": None,
                    "clause": "1",
                    "authority_rank": 1,
                    "status": "current",
                    "text": "Access only through a unique client API key.",
                }
            ]
        )
        pages = [
            {
                "document": "01_SEBI_Retail-Algo.pdf",
                "page": 1,
                "block": None,
                "text": "This page contains older wording.",
            },
            {
                "document": "01_SEBI_Retail-Algo.pdf",
                "page": 2,
                "block": None,
                "text": "Access only through a unique client API key.",
            },
        ]
        return CompliancePipeline(gateway, search, pages), gateway, search

    def test_pipeline_runs_all_stages_repairs_page_and_moves_unsupported_claim(self) -> None:
        pipeline, gateway, search = self.make_pipeline()

        result = pipeline.run("A broker wants to provide API access to retail clients.")

        self.assertEqual(gateway.calls, ["understand", "draft", "verify"])
        self.assertEqual(len(search.queries), 4)
        self.assertEqual(
            set(result),
            {"plan", "not_allowed", "open_questions", "usage"},
        )
        self.assertEqual(
            set(result["usage"]),
            {"cost_usd", "input_tokens", "output_tokens", "latency_ms", "models"},
        )
        self.assertEqual(result["plan"][0]["citations"][0]["page"], 2)
        self.assertEqual(result["not_allowed"], [])
        self.assertEqual(
            result["open_questions"][-1]["why_unclear"],
            "The quote is insufficient.",
        )
        self.assertEqual(result["usage"]["input_tokens"], 30)
        self.assertEqual(result["usage"]["output_tokens"], 15)
        self.assertAlmostEqual(result["usage"]["cost_usd"], 0.003)

    def test_verifier_receives_not_allowed_semantics_and_can_keep_supported_prohibition(self) -> None:
        verify_response = json.dumps(
            {
                "results": [
                    {"id": "C1", "supported": True, "reason": "Directly stated."},
                    {"id": "C2", "supported": True, "reason": "Unique keys exclude sharing."},
                ]
            }
        )
        pipeline, gateway, _ = self.make_pipeline(verify_response=verify_response)

        result = pipeline.run("A broker wants to provide API access to retail clients.")

        verify_call = next(messages for step, messages in gateway.messages if step == "verify")
        verify_input = json.loads(verify_call[1]["content"])
        self.assertEqual(verify_input["claims"][1]["section"], "not_allowed")
        self.assertIn("It does not endorse that action.", verify_call[0]["content"])
        self.assertEqual(len(result["not_allowed"]), 1)

    def test_pipeline_accepts_json_in_markdown_fences_at_each_llm_stage(self) -> None:
        pipeline, gateway, _ = self.make_pipeline()
        for step in ("understand", "draft", "verify"):
            response = gateway.responses[step][0]
            gateway.responses[step][0] = f"```json\n{response}\n```"

        result = pipeline.run("A broker wants to provide API access to retail clients.")

        self.assertEqual(len(result["plan"]), 1)
        self.assertEqual(gateway.calls, ["understand", "draft", "verify"])

    def test_no_current_retrieval_returns_an_open_question_without_drafting(self) -> None:
        pipeline, gateway, _ = self.make_pipeline(
            hits=[
                {
                    "chunk_id": "old-chunk",
                    "document": "old.pdf",
                    "page": 1,
                    "status": "superseded",
                    "text": "superseded rule",
                }
            ]
        )

        result = pipeline.run("A broker is considering a new trading API.")

        self.assertEqual(gateway.calls, ["understand"])
        self.assertEqual(result["plan"], [])
        self.assertEqual(result["not_allowed"], [])
        self.assertEqual(len(result["open_questions"]), 1)

    def test_retrieval_relevance_is_not_overridden_by_document_authority_boosts(self) -> None:
        pipeline, _, _ = self.make_pipeline(
            hits=[
                {
                    "chunk_id": "doc-11-market-orders",
                    "document": "11_NSE_2026-04-30_Trading-Software-Circular.pdf",
                    "page": 40,
                    "authority_rank": 2,
                    "status": "current",
                    "text": "Market orders are not permitted for algo orders.",
                },
                {
                    "chunk_id": "doc-01-general-framework",
                    "document": "01_SEBI_2025-02-04_Retail-Algo-Framework.pdf",
                    "page": 1,
                    "authority_rank": 1,
                    "status": "current",
                    "text": "General framework for retail algorithmic trading.",
                },
            ]
        )

        sources = pipeline._retrieve(["market orders for algo orders"])

        self.assertEqual(
            sources[0]["document"],
            "11_NSE_2026-04-30_Trading-Software-Circular.pdf",
        )

    def test_invalid_understanding_json_is_repaired_once(self) -> None:
        pipeline, gateway, _ = self.make_pipeline(
            understand_response="not json"
        )
        gateway.responses["understand"].append(understanding_json())
        pipeline.searcher.hits = []

        pipeline.run("A broker is considering a new trading API.")

        self.assertEqual(gateway.calls, ["understand", "understand"])

    def test_pipeline_errors_retain_request_cost_spent_before_failure(self) -> None:
        pipeline, gateway, _ = self.make_pipeline(understand_response="not json")
        gateway.responses["understand"].append("still not json")
        gateway.responses["understand"].append("not valid yet")

        with self.assertRaisesRegex(
            PipelineOutputError,
            "output remained invalid",
        ) as context:
            pipeline.run(
                "A broker is considering a new trading API.",
                max_cost_usd=1.0,
            )

        self.assertAlmostEqual(context.exception.request_cost_usd, 0.003)

    def test_quote_check_accepts_small_ocr_differences_but_rejects_missing_text(self) -> None:
        self.assertTrue(
            quote_exists(
                "Trading Members must maintain complete records.",
                "Trading Members must mainta1n complete records.",
            )
        )
        self.assertFalse(
            quote_exists("This sentence is not present.", "Different regulatory text.")
        )
        self.assertFalse(
            quote_exists(
                "alpha bravo charlie delta echo foxtrot",
                (
                    "alpha noise noise noise noise noise bravo noise noise noise noise "
                    "noise charlie noise noise noise noise noise delta noise noise noise "
                    "noise noise echo noise noise noise noise noise foxtrot"
                ),
            )
        )

    def test_verbatim_quote_check_rejects_a_near_match_that_changes_polarity(self) -> None:
        self.assertFalse(
            quote_exists(
                "API access may not be provided through a unique vendor-client key.",
                "API access may be provided through a unique vendor-client key.",
            )
        )


if __name__ == "__main__":
    unittest.main()
