import unittest

from ingest.clean import clean_record, remove_prior_text


class CleanTextTests(unittest.TestCase):
    def test_removes_historical_wording_and_preserves_following_footnotes(self) -> None:
        lines = [
            "Current provision.",
            "1 Substituted by amendment. Prior to substitution, clause (f) read as under:",
            "Old wording that must not be retrieved.",
            "2 Inserted by amendment.",
            "Current explanatory note.",
        ]

        cleaned, removed = remove_prior_text(lines)

        self.assertEqual(removed, 1)
        self.assertEqual(
            cleaned,
            [
                "Current provision.",
                "1 Substituted by amendment.",
                "2 Inserted by amendment.",
                "Current explanatory note.",
            ],
        )

    def test_clean_record_strips_page_furniture_and_omitted_text(self) -> None:
        record = {
            "document": "14_SEBI_RA-Regulations_as-of-2026-10-10.pdf",
            "page": 35,
            "text": (
                "National Stock Exchange of India Limited\n"
                "Current provision.\n"
                "Page 35 of 38\n"
                "* Omitted by amendment. Prior to omission, Paragraph 6 read as under:\n"
                "Old wording that must not be retrieved."
            ),
            "quality_flags": [],
        }

        cleaned, removed = clean_record(record)

        self.assertEqual(removed["headers"], 1)
        self.assertEqual(removed["page_numbers"], 1)
        self.assertEqual(removed["prior_text_blocks"], 1)
        self.assertIn("Current provision.", cleaned["text"])
        self.assertIn("* Omitted by amendment.", cleaned["text"])
        self.assertNotIn("Old wording", cleaned["text"])
        self.assertIn("prior_text_removed", cleaned["quality_flags"])


if __name__ == "__main__":
    unittest.main()
