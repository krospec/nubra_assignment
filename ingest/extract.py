from __future__ import annotations

from bisect import bisect_left, bisect_right
import argparse
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import pymupdf

WORD_RE = re.compile(r"\b[\w'-]+\b", re.UNICODE)
DOC03_OCR_PAGES = {2, 3, 4, 6}
DOC16_PREFIX = "16_SEBI_2026-06_Trading-Software-and-2FA"
WORD_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W_TAG = f"{{{WORD_NS}}}"
DOC16_MANUAL_PAGE_TEXT = {
    123: "",
    147: (
        "000000001000,00\n"
        "000000000200,00\n"
        "20020822 10:20:33\n"
        ":20C::PROC//123123123\n"
        ":16S:OTHRPRTY"
    ),
    151: (
        "Annexure IV\n"
        "Block Diagram of the STP System for inter STP Service Provider\n"
        "Transfer of messages\n"
        "Sending STP Service Provider\n"
        "Sending STP User\n"
        "STP CENTRALISED HUB\n"
        "Recipient STP Service Provider\n"
        "Receiving STP User\n"
        "Message flow\n"
        "Acknowledgement"
    ),
    176: "",
    183: "",
    192: "",
}
# Doc 16 marks edits with short filled rectangles in these colors.
REDLINE_COLORS = (
    (0.71, 0.0314, 0.18),
    (0.106, 0.612, 0.671),
    (0.953, 0.494, 0.263),
    (0.388, 0.196, 0.467),
)


def word_count(text: str) -> int:
    return len(WORD_RE.findall(text))


@lru_cache(maxsize=1)
def tessdata_directory() -> str:
    configured = os.environ.get("TESSDATA_PREFIX")
    if configured:
        directory = Path(configured)
        if (directory / "eng.traineddata").is_file():
            return str(directory)
        raise RuntimeError(
            f"TESSDATA_PREFIX does not contain eng.traineddata: {directory}"
        )

    try:
        directory = Path(pymupdf.get_tessdata())
    except RuntimeError as detection_error:
        if sys.platform == "win32":
            candidates = (
                Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
                / "Tesseract-OCR"
                / "tessdata",
                Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
                / "Tesseract-OCR"
                / "tessdata",
            )
            for directory in candidates:
                if (directory / "eng.traineddata").is_file():
                    return str(directory)
        if sys.platform.startswith("linux"):
            candidates = (
                Path("/usr/share/tesseract-ocr/5/tessdata"),
                Path("/usr/share/tesseract-ocr/4.00/tessdata"),
                Path("/usr/share/tessdata"),
            )
            for directory in candidates:
                if (directory / "eng.traineddata").is_file():
                    return str(directory)
        raise RuntimeError(
            "Tesseract English data was not found. Install Tesseract with the "
            "English language pack or set TESSDATA_PREFIX to its tessdata directory."
        ) from detection_error
    if not (directory / "eng.traineddata").is_file():
        raise RuntimeError(
            f"Tesseract English language data is missing from: {directory}"
        )
    return str(directory)


def extract_doc16_current_text(page: pymupdf.Page) -> tuple[str, int]:
    marks: list[pymupdf.Rect] = []
    for drawing in page.get_drawings():
        fill = drawing.get("fill")
        rect = drawing.get("rect")
        if (
            fill is None
            or rect is None
            or rect.height > 1.5
            or rect.width < 0.75
            or not any(
                all(abs(actual - expected) <= 0.02 for actual, expected in zip(fill, color))
                for color in REDLINE_COLORS
            )
        ):
            continue
        marks.append(rect)

    characters: list[tuple[float, tuple[float, float, float, float], str]] = []
    for block in page.get_text("rawdict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                for character in span.get("chars", []):
                    bbox = character["bbox"]
                    center_y = (bbox[1] + bbox[3]) / 2
                    characters.append((center_y, bbox, character["c"]))
    characters.sort(key=lambda item: item[0])
    character_centers = [item[0] for item in characters]

    words_by_line: dict[tuple[int, int], list[tuple[float, float, int, str]]] = defaultdict(list)
    removed_characters = 0
    for word in page.get_text("words", sort=False):
        x0, y0, x1, y1, text, block_number, line_number, word_number = word[:8]
        start = bisect_left(character_centers, y0 - 0.1)
        end = bisect_right(character_centers, y1 + 0.1)
        word_characters = sorted(
            (
                (bbox[0], bbox[1], bbox[2], bbox[3], character)
                for _, bbox, character in characters[start:end]
                if bbox[0] >= x0 - 0.1
                and bbox[2] <= x1 + 0.1
                and bbox[1] >= y0 - 0.1
                and bbox[3] <= y1 + 0.1
                and character not in {" ", "\t"}
            ),
            key=lambda item: item[0],
        )
        if "".join(character for _, _, _, _, character in word_characters) != text:
            kept_text = text
        else:
            kept: list[str] = []
            for char_x0, char_y0, char_x1, char_y1, character in word_characters:
                char_height = char_y1 - char_y0
                is_struck = any(
                    max(0.0, min(char_x1, mark.x1) - max(char_x0, mark.x0))
                    >= (char_x1 - char_x0) * 0.45
                    and char_y0 + char_height * 0.3
                    <= (mark.y0 + mark.y1) / 2
                    <= char_y0 + char_height * 0.7
                    for mark in marks
                )
                if is_struck:
                    removed_characters += 1
                else:
                    kept.append(character)
            kept_text = "".join(kept)

        if kept_text:
            words_by_line[(block_number, line_number)].append(
                (x0, x1, word_number, kept_text)
            )

    lines: list[tuple[int, str]] = []
    for (block_number, _), words in sorted(words_by_line.items()):
        line_text = ""
        previous_x1: float | None = None
        for x0, x1, _, text in sorted(words, key=lambda item: item[2]):
            if line_text and previous_x1 is not None and x0 - previous_x1 > 1.0:
                line_text += " "
            line_text += text
            previous_x1 = x1
        if line_text:
            lines.append((block_number, line_text))

    output: list[str] = []
    previous_block: int | None = None
    for block_number, line_text in lines:
        if previous_block is not None and block_number != previous_block:
            output.append("")
        output.append(line_text)
        previous_block = block_number
    return "\n".join(output), removed_characters


def extract_pdf(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    document_name = path.name
    is_doc03 = document_name.startswith("03_NSE_2025-05-05_Implementation-Standards")
    is_doc16 = document_name.startswith(DOC16_PREFIX)

    with pymupdf.open(path) as document:
        for page_number, page in enumerate(document, start=1):
            text_layer = page.get_text("text")
            text_layer_words = word_count(text_layer)
            doc16_text, doc16_removed_characters = (
                extract_doc16_current_text(page) if is_doc16 else (text_layer, 0)
            )
            ocr_required = text_layer_words < 40 or (
                is_doc03 and page_number in DOC03_OCR_PAGES
            )
            ocr_text: str | None = None

            if ocr_required:
                text_page = page.get_textpage_ocr(
                    language="eng",
                    dpi=300,
                    full=True,
                    tessdata=tessdata_directory(),
                )
                ocr_text = page.get_text("text", textpage=text_page)

            ocr_words = word_count(ocr_text) if ocr_text is not None else None
            use_ocr = ocr_text is not None and (
                text_layer_words == 0 or (ocr_words is not None and ocr_words > text_layer_words)
            )
            manually_resolved = is_doc16 and page_number in DOC16_MANUAL_PAGE_TEXT
            if manually_resolved:
                selected_text = DOC16_MANUAL_PAGE_TEXT[page_number]
                extraction = "manual"
            elif use_ocr:
                selected_text = ocr_text
                extraction = "ocr"
            elif is_doc16:
                selected_text = doc16_text
                extraction = "text"
            else:
                selected_text = text_layer
                extraction = "text"
            selected_words = word_count(selected_text or "")
            quality_flags: list[str] = []

            if selected_words < 40:
                quality_flags.append("low_text")
            if is_doc16:
                quality_flags.append(
                    "tracked_changes_manually_resolved"
                    if manually_resolved
                    else "tracked_changes_uncertain"
                    if ocr_required
                    else "tracked_changes_resolved"
                )

            record: dict[str, object] = {
                "document": document_name,
                "page": page_number,
                "text": selected_text,
                "text_layer": text_layer,
                "extraction": extraction,
                "ocr_attempted": ocr_required,
                "word_count": selected_words,
                "quality_flags": quality_flags,
                "status": (
                    "uncertain"
                    if is_doc16 and ocr_required and not manually_resolved
                    else "current"
                    if is_doc16
                    else "unclassified"
                ),
            }
            if is_doc16:
                record["tracked_changes_removed_characters"] = doc16_removed_characters
            if ocr_text is not None:
                record["ocr_text"] = ocr_text
                record["ocr_word_count"] = ocr_words
            records.append(record)

    return records


def element_text(element: ET.Element) -> str:
    text = "".join(node.text or "" for node in element.iter(f"{W_TAG}t"))
    return " ".join(text.split())


def extract_docx(path: Path) -> list[dict[str, object]]:
    with ZipFile(path) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))

    body = root.find(f"{W_TAG}body")
    if body is None:
        raise ValueError(f"Missing Word document body: {path.name}")

    records: list[dict[str, object]] = []
    for block_number, block in enumerate(body, start=1):
        if block.tag == f"{W_TAG}p":
            text = element_text(block)
            block_type = "paragraph"
            style = block.find(f"{W_TAG}pPr/{W_TAG}pStyle")
            style_id = style.get(f"{W_TAG}val") if style is not None else None
        elif block.tag == f"{W_TAG}tbl":
            rows: list[str] = []
            for row in block.findall(f"{W_TAG}tr"):
                cells = [
                    element_text(cell)
                    for cell in row.findall(f"{W_TAG}tc")
                ]
                rows.append(" | ".join(cell for cell in cells if cell))
            text = "\n".join(row for row in rows if row)
            block_type = "table"
            style_id = None
        else:
            continue

        if not text:
            continue
        records.append(
            {
                "document": path.name,
                "page": None,
                "block": block_number,
                "block_type": block_type,
                "style": style_id,
                "text": text,
                "extraction": "docx",
                "word_count": word_count(text),
                "quality_flags": ["no_page_number"],
                "status": "unclassified",
            }
        )

    return records


def write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="\n") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary_path.replace(path)


def main() -> None:
    repository_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Extract page-wise text from the source corpus.")
    parser.add_argument(
        "--documents",
        type=Path,
        default=repository_root / "documents",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repository_root / "data" / "index",
    )
    args = parser.parse_args()

    records: list[dict[str, object]] = []
    for path in sorted(args.documents.iterdir()):
        if path.suffix.lower() == ".pdf":
            records.extend(extract_pdf(path))
        elif path.suffix.lower() == ".docx":
            records.extend(extract_docx(path))

    pages_path = args.output / "pages.jsonl"
    write_jsonl(pages_path, records)

    pdf_records = [record for record in records if record["extraction"] != "docx"]
    docx_records = [record for record in records if record["extraction"] == "docx"]
    report = {
        "documents": len({record["document"] for record in records}),
        "pdf_pages": len(pdf_records),
        "docx_blocks": len(docx_records),
        "ocr_attempted_pages": sum(bool(record["ocr_attempted"]) for record in pdf_records),
        "ocr_selected_pages": sum(record["extraction"] == "ocr" for record in pdf_records),
        "ocr_attempted_page_refs": [
            {"document": record["document"], "page": record["page"]}
            for record in pdf_records
            if record["ocr_attempted"]
        ],
        "ocr_selected_page_refs": [
            {"document": record["document"], "page": record["page"]}
            for record in pdf_records
            if record["extraction"] == "ocr"
        ],
        "low_text_pages": [
            {"document": record["document"], "page": record["page"]}
            for record in pdf_records
            if "low_text" in record["quality_flags"]
        ],
        "uncertain_document_pages": sum(
            record["status"] == "uncertain" for record in pdf_records
        ),
        "tracked_changes_resolved_pages": sum(
            any(
                flag in record["quality_flags"]
                for flag in (
                    "tracked_changes_resolved",
                    "tracked_changes_manually_resolved",
                )
            )
            for record in pdf_records
        ),
        "tracked_changes_manually_resolved_pages": sum(
            "tracked_changes_manually_resolved" in record["quality_flags"]
            for record in pdf_records
        ),
        "tracked_changes_removed_characters": sum(
            int(record.get("tracked_changes_removed_characters", 0))
            for record in pdf_records
        ),
    }
    report_path = args.output / "extraction_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Wrote {pages_path}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
