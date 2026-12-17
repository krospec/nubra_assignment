from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HEADER_RE = re.compile(
    r"^\s*(?:National Stock Exchange of India Limited|Continuation Sheet|"
    r"Non-Confidential|Q\s*NSE|ee)\s*$",
    re.IGNORECASE,
)
PAGE_NUMBER_RE = re.compile(r"^\s*Page\s+\d+\s+of\s+\d+\s*$", re.IGNORECASE)
PRIOR_TEXT_RE = re.compile(
    r"prior to (?:the |its )?(?:substitution|amendment|omission|insertion)\b",
    re.IGNORECASE,
)
FOOTNOTE_START_RE = re.compile(
    r"^\s*(?:\d+|\*)\s+(?:Inserted|Substituted|Omitted|Amended|Replaced)\b",
    re.IGNORECASE,
)
REGULATION_HEADING_RE = re.compile(
    r"^\s*(?:\d+[A-Z]?\.|\([a-z0-9]+\)|CHAPTER\b)",
    re.IGNORECASE,
)


def remove_prior_text(lines: list[str]) -> tuple[list[str], int]:
    cleaned: list[str] = []
    removed_blocks = 0
    index = 0

    while index < len(lines):
        line = lines[index]
        match = PRIOR_TEXT_RE.search(line)
        if match is None:
            cleaned.append(line)
            index += 1
            continue

        prefix = line[: match.start()].rstrip()
        if prefix:
            cleaned.append(prefix)
        removed_blocks += 1
        index += 1
        while (
            index < len(lines)
            and lines[index].strip()
            and not FOOTNOTE_START_RE.match(lines[index])
            and not REGULATION_HEADING_RE.match(lines[index])
        ):
            index += 1

    return cleaned, removed_blocks


def clean_record(record: dict[str, object]) -> tuple[dict[str, object], dict[str, int]]:
    raw_text = str(record["text"])
    lines = raw_text.splitlines()
    removed_headers = 0
    removed_page_numbers = 0

    retained: list[str] = []
    for line in lines:
        if HEADER_RE.match(line):
            removed_headers += 1
        elif PAGE_NUMBER_RE.match(line):
            removed_page_numbers += 1
        else:
            retained.append(line)

    removed_prior_blocks = 0
    if str(record["document"]).startswith(
        ("13_SEBI_RA-Regulations_", "14_SEBI_RA-Regulations_")
    ):
        retained, removed_prior_blocks = remove_prior_text(retained)

    cleaned_text = re.sub(r"\n{3,}", "\n\n", "\n".join(retained)).strip()
    updated = dict(record)
    updated["raw_text"] = raw_text
    updated["text"] = cleaned_text
    existing_flags = record.get("quality_flags", [])
    if not isinstance(existing_flags, list) or not all(
        isinstance(flag, str) for flag in existing_flags
    ):
        raise ValueError(f"Invalid quality_flags in record for {record['document']}")
    quality_flags = existing_flags.copy()
    updated["quality_flags"] = quality_flags
    updated["prior_text_blocks_removed"] = removed_prior_blocks
    if removed_prior_blocks:
        quality_flags.append("prior_text_removed")
    if "\ufffd" in cleaned_text:
        quality_flags.append("replacement_character")

    return updated, {
        "headers": removed_headers,
        "page_numbers": removed_page_numbers,
        "prior_text_blocks": removed_prior_blocks,
    }


def main() -> None:
    repository_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Clean extracted document text conservatively.")
    parser.add_argument(
        "--input",
        type=Path,
        default=repository_root / "data" / "index" / "pages.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repository_root / "data" / "index" / "clean_pages.jsonl",
    )
    args = parser.parse_args()

    cleaned_records: list[dict[str, object]] = []
    totals = {"headers": 0, "page_numbers": 0, "prior_text_blocks": 0}
    prior_text_pages: list[dict[str, object]] = []
    for line in args.input.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        cleaned, removed = clean_record(record)
        cleaned_records.append(cleaned)
        for key, value in removed.items():
            totals[key] += value
        if removed["prior_text_blocks"]:
            prior_text_pages.append(
                {"document": record["document"], "page": record["page"]}
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="\n") as output:
        for record in cleaned_records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary_path.replace(args.output)

    report = {
        "records": len(cleaned_records),
        "removed_headers": totals["headers"],
        "removed_page_numbers": totals["page_numbers"],
        "removed_prior_text_blocks": totals["prior_text_blocks"],
        "prior_text_pages": prior_text_pages,
        "uncertain_document_pages": sum(
            record["status"] == "uncertain"
            for record in cleaned_records
            if record["extraction"] != "docx"
        ),
    }
    report_path = args.output.parent / "cleaning_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Wrote {args.output}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
