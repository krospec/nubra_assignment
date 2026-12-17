from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

from ingest.extract import (
    REDLINE_COLORS,
    extract_doc16_current_text,
    extract_pdf,
    tessdata_directory,
)

ROOT = Path(__file__).resolve().parents[2]


class ExtractionTests(unittest.TestCase):
    def test_removes_struck_characters_but_keeps_underlined_insertions(self) -> None:
        document = pymupdf.open()
        try:
            page = document.new_page()
            page.insert_text((72, 72), "vi.c) current", fontsize=12, color=REDLINE_COLORS[0])
            words = page.get_text("words")
            label = next(word for word in words if word[4] == "vi.c)")
            current = next(word for word in words if word[4] == "current")
            label_characters = [
                character
                for block in page.get_text("rawdict")["blocks"]
                for line in block.get("lines", [])
                for span in line["spans"]
                for character in span.get("chars", [])
                if label[0] <= character["bbox"][0]
                and character["bbox"][2] <= label[2]
            ]
            strike_end = max(character["bbox"][2] for character in label_characters[:3])
            strike_center = sum(
                (character["bbox"][1] + character["bbox"][3]) / 2
                for character in label_characters[:3]
            ) / 3
            page.draw_rect(
                pymupdf.Rect(label[0], strike_center - 0.3, strike_end, strike_center + 0.3),
                color=None,
                fill=REDLINE_COLORS[0],
                overlay=True,
            )
            page.draw_rect(
                pymupdf.Rect(current[0], current[3] - 0.2, current[2], current[3] + 0.4),
                color=None,
                fill=REDLINE_COLORS[0],
                overlay=True,
            )

            text, removed_characters = extract_doc16_current_text(page)
        finally:
            document.close()

        self.assertIn("c) current", text)
        self.assertNotIn("vi.", text)
        self.assertEqual(removed_characters, 3)

    def test_doc16_current_text_keeps_insertions_and_drops_deletions(self) -> None:
        path = ROOT / "documents" / "16_SEBI_2026-06_Trading-Software-and-2FA.pdf"
        with pymupdf.open(path) as document:
            security_text, _ = extract_doc16_current_text(document[7])
            algorithm_text, _ = extract_doc16_current_text(document[45])

        self.assertIn("Strong and latest Security/Cryptographic Protocols", security_text)
        self.assertNotIn("Secured Socket", security_text)
        self.assertIn("c) Audit of firewall configuration", security_text)
        self.assertIn("6.1.1. Algorithmic Trading", algorithm_text)
        self.assertNotIn("7.1.1.6.1.1.", algorithm_text)

    def test_text_layer_doc16_pages_are_marked_current_after_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "16_SEBI_2026-06_Trading-Software-and-2FA-test.pdf"
            document = pymupdf.open()
            page = document.new_page()
            for line_number in range(10):
                page.insert_text(
                    (50, 60 + line_number * 20),
                    "Current rule applies to broker clients.",
                    fontsize=10,
                )
            document.save(path)
            document.close()

            record = extract_pdf(path)[0]

        self.assertEqual(record["status"], "current")
        self.assertIn("tracked_changes_resolved", record["quality_flags"])
        self.assertEqual(record["tracked_changes_removed_characters"], 0)

    def test_windows_tessdata_is_found_when_tesseract_is_not_on_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tessdata = Path(directory) / "Tesseract-OCR" / "tessdata"
            tessdata.mkdir(parents=True)
            (tessdata / "eng.traineddata").touch()
            tessdata_directory.cache_clear()
            with (
                patch.dict(os.environ, {"ProgramFiles": directory}, clear=True),
                patch("ingest.extract.sys.platform", "win32"),
                patch(
                    "ingest.extract.pymupdf.get_tessdata",
                    side_effect=RuntimeError("Tesseract is not on PATH"),
                ),
            ):
                detected = tessdata_directory()
            tessdata_directory.cache_clear()

        self.assertEqual(detected, str(tessdata))

    def test_linux_tessdata_fallbacks_are_checked_when_pymupdf_detection_fails(self) -> None:
        tessdata_directory.cache_clear()
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("ingest.extract.sys.platform", "linux"),
            patch(
                "ingest.extract.pymupdf.get_tessdata",
                side_effect=RuntimeError("Tesseract is not on PATH"),
            ),
            patch(
                "ingest.extract.Path.is_file",
                new=lambda path: (
                    path.as_posix() == "/usr/share/tessdata/eng.traineddata"
                ),
            ),
        ):
            detected = tessdata_directory()
        tessdata_directory.cache_clear()

        self.assertEqual(detected.replace("\\", "/"), "/usr/share/tessdata")


if __name__ == "__main__":
    unittest.main()
