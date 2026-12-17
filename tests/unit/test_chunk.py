import unittest

from ingest.chunk import (
    chunk_record,
    matches_target,
    split_long_text,
    split_units,
    word_count,
)


class ChunkingTests(unittest.TestCase):
    def test_splits_inline_and_standalone_clause_labels(self) -> None:
        units = split_units(
            "A. API standards\n"
            "1.\n"
            "First rule.\n"
            "2. Second rule.\n"
            "C.4 Third-party definition."
        )

        self.assertEqual([label for label, _ in units], ["A", "1", "2", "C.4"])

    def test_year_on_its_own_line_continues_the_current_clause(self) -> None:
        units = split_units("b) Applicable from August 01,\n2025.\n8. Next rule.")

        self.assertEqual([label for label, _ in units], ["b)", "8"])
        self.assertIn("2025.", units[0][1])

    def test_target_text_matching_normalizes_line_breaks(self) -> None:
        record = {"document": "timeline.pdf", "page": 6}
        target = {
            "document": "timeline.pdf",
            "pages": [6],
            "text_contains": ["August 01, 2025"],
        }

        self.assertTrue(
            matches_target(
                record,
                "b",
                "Applicable from August 01,\n2025.",
                target,
            )
        )

    def test_long_text_respects_word_limit(self) -> None:
        text = " ".join(["term/value"] * 400)

        chunks = split_long_text(text, max_words=350)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(word_count(chunk) <= 350 for chunk in chunks))

    def test_repeated_clause_labels_get_unique_chunk_ids(self) -> None:
        document = "01_SEBI_2025-02-04_Retail-Algo-Framework.pdf"
        record = {
            "document": document,
            "page": 3,
            "text": "1. First rule.\n1. Second rule.",
            "extraction": "text",
        }
        supersession = {
            "documents": {
                document: {
                    "issuer": "SEBI",
                    "authority": "sebi_circular",
                    "date": "2025-02-04",
                    "status": "current",
                }
            },
            "authority_ranks": {"sebi_circular": 1},
            "amendments": [],
        }

        chunks = chunk_record(record, supersession, max_words=350)

        self.assertEqual(len(chunks), 2)
        self.assertEqual(len({chunk["chunk_id"] for chunk in chunks}), 2)
        self.assertEqual([chunk["clause"] for chunk in chunks], ["1", "1"])

    def test_uncertain_page_stays_excluded_when_document_is_current(self) -> None:
        document = "16_SEBI_2026-06_Trading-Software-and-2FA.pdf"
        record = {
            "document": document,
            "page": 123,
            "text": "OCR text whose tracked changes could not be resolved.",
            "extraction": "ocr",
            "status": "uncertain",
        }
        supersession = {
            "documents": {
                document: {
                    "issuer": "SEBI",
                    "authority": "sebi_circular",
                    "date": "2026-06",
                    "status": "current",
                }
            },
            "authority_ranks": {"sebi_circular": 1},
            "amendments": [],
        }

        chunks = chunk_record(record, supersession, max_words=350)

        self.assertTrue(chunks)
        self.assertTrue(all(chunk["status"] == "uncertain" for chunk in chunks))


if __name__ == "__main__":
    unittest.main()
