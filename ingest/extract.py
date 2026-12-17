from __future__ import annotations

import argparse
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import pymupdf

WORD_RE = re.compile(r"\b[\w'-]+\b", re.UNICODE)
DOC03_OCR_PAGES = {2, 3, 4, 6}
DOC16_PREFIX = "16_SEBI_2026-06_Trading-Software-and-2FA"
WORD_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W_TAG = f"{{{WORD_NS}}}"


def word_count(text: str) -> int:
    return len(WORD_RE.findall(text))


def extract_pdf(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    document_name = path.name
    is_doc03 = document_name.startswith("03_NSE_2025-05-05_Implementation-Standards")
    is_doc16 = document_name.startswith(DOC16_PREFIX)

    with pymupdf.open(path) as document:
        for page_number, page in enumerate(document, start=1):
            text_layer = page.get_text("text")
            text_layer_words = word_count(text_layer)
            ocr_required = text_layer_words < 40 or (
                is_doc03 and page_number in DOC03_OCR_PAGES
            )
            ocr_text: str | None = None

            if ocr_required:
                text_page = page.get_textpage_ocr(language="eng", dpi=300, full=True)
                ocr_text = page.get_text("text", textpage=text_page)

            ocr_words = word_count(ocr_text) if ocr_text is not None else None
            use_ocr = ocr_text is not None and (
                text_layer_words == 0 or (ocr_words is not None and ocr_words > text_layer_words)
            )
            selected_text = ocr_text if use_ocr else text_layer
            selected_words = word_count(selected_text or "")
            quality_flags: list[str] = []

            if selected_words < 40:
                quality_flags.append("low_text")
            if is_doc16:
                quality_flags.append("tracked_changes_uncertain")

            record: dict[str, object] = {
                "document": document_name,
                "page": page_number,
                "text": selected_text,
                "text_layer": text_layer,
                "extraction": "ocr" if use_ocr else "text",
                "ocr_attempted": ocr_required,
                "word_count": selected_words,
                "quality_flags": quality_flags,
                "status": "uncertain" if is_doc16 else "unclassified",
            }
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
