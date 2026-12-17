from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import yaml

LABEL = (
    r"(?:"
    r"\d+(?:\.\d+)+(?:\([A-Za-z0-9]+\))*\.?"
    r"|\d{1,3}[.)]"
    r"|[A-Z]\.\d+(?:\.\d+)*(?:\([A-Za-z0-9]+\))*\.?"
    r"|[A-Z]\.[a-z](?:\.\d+)*(?:\([A-Za-z0-9]+\))*\.?"
    r"|[A-Z]\."
    r"|[a-z][.)]"
    r"|\((?:\d+[A-Za-z]?|[a-z]{1,4}|[A-Z])\)"
    r"|Q\d+[.)]?"
    r")"
)
INLINE_LABEL_RE = re.compile(rf"^\s*(?P<label>{LABEL})\s+(?P<body>\S.*)$")
LABEL_ONLY_RE = re.compile(rf"^\s*(?P<label>{LABEL})\s*$")
WORD_RE = re.compile(r"\b[\w'-]+\b", re.UNICODE)
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def word_count(text: str) -> int:
    return len(WORD_RE.findall(text))


def normalize_label(label: str) -> str:
    normalized = label.strip()
    if normalized.endswith("."):
        normalized = normalized[:-1]
    return normalized


def split_units(text: str) -> list[tuple[str | None, str]]:
    units: list[tuple[str | None, str]] = []
    current_label: str | None = None
    current_lines: list[str] = []

    def flush() -> None:
        nonlocal current_label, current_lines
        content = "\n".join(current_lines).strip()
        if content:
            units.append((current_label, content))
        current_label = None
        current_lines = []

    for line in text.splitlines():
        inline_match = INLINE_LABEL_RE.match(line)
        only_match = LABEL_ONLY_RE.match(line)
        match = inline_match or only_match
        if match is not None:
            flush()
            current_label = normalize_label(match.group("label"))
            current_lines = [line]
        else:
            current_lines.append(line)

    flush()
    return units


def split_long_text(text: str, max_words: int) -> list[str]:
    if word_count(text) <= max_words:
        return [text]

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    def flush() -> None:
        nonlocal current, current_words
        if current:
            chunks.append(" ".join(current))
        current = []
        current_words = 0

    for sentence in SENTENCE_RE.split(text):
        sentence_word_count = word_count(sentence)
        if sentence_word_count > max_words:
            flush()
            part: list[str] = []
            for token in sentence.split():
                candidate = " ".join((*part, token))
                if part and word_count(candidate) > max_words:
                    chunks.append(" ".join(part))
                    part = [token]
                else:
                    part.append(token)
            if part:
                chunks.append(" ".join(part))
            continue
        if current_words + sentence_word_count > max_words:
            flush()
        current.append(sentence)
        current_words += sentence_word_count

    flush()
    return chunks


def matches_target(
    record: dict[str, Any],
    clause: str | None,
    text: str,
    target: dict[str, Any],
) -> bool:
    if record["document"] != target["document"]:
        return False
    if "pages" in target and record.get("page") not in target["pages"]:
        return False
    if "blocks" in target and record.get("block") not in target["blocks"]:
        return False
    if "clauses" in target and clause not in target["clauses"]:
        return False
    if "text_contains" in target:
        normalized_text = " ".join(text.split()).casefold()
        if not all(
            " ".join(str(term).split()).casefold() in normalized_text
            for term in target["text_contains"]
        ):
            return False
    return True


def resolve_status(
    record: dict[str, Any],
    clause: str | None,
    text: str,
    supersession: dict[str, Any],
) -> dict[str, Any]:
    document = record["document"]
    metadata = supersession["documents"].get(document)
    if metadata is None:
        raise ValueError(f"No supersession metadata for {document}")

    result: dict[str, Any] = {
        "status": metadata["status"],
        "replaced_by": metadata.get("replaced_by"),
        "amendment_id": None,
        "amended_by": None,
        "topic": None,
    }

    if record.get("status") == "uncertain":
        result["status"] = "uncertain"
        return result

    if metadata["status"] in {"superseded", "uncertain"}:
        return result

    matches: list[dict[str, Any]] = []
    for amendment in supersession.get("amendments", []):
        if any(
            matches_target(record, clause, text, target)
            for target in amendment["targets"]
        ):
            matches.append(amendment)
    if len(matches) > 1:
        ids = ", ".join(amendment["id"] for amendment in matches)
        raise ValueError(f"Overlapping supersession rules for {document}: {ids}")
    if matches:
        amendment = matches[0]
        result.update(
            status="amended_in_part",
            amendment_id=amendment["id"],
            amended_by=amendment["by"],
            topic=amendment.get("topic"),
        )
    return result


def chunk_record(
    record: dict[str, Any],
    supersession: dict[str, Any],
    max_words: int,
) -> list[dict[str, Any]]:
    units = split_units(str(record["text"]))
    if record["extraction"] == "docx":
        units = [(None, str(record["text"]))]

    metadata = supersession["documents"].get(record["document"])
    if metadata is None:
        raise ValueError(f"No supersession metadata for {record['document']}")
    authority = metadata["authority"]
    authority_rank = supersession["authority_ranks"].get(authority)
    if authority_rank is None:
        raise ValueError(f"No authority rank configured for {authority}")

    chunks: list[dict[str, Any]] = []
    for unit_number, (clause, unit_text) in enumerate(units, start=1):
        parts = split_long_text(unit_text, max_words)
        for part_number, text in enumerate(parts, start=1):
            status = resolve_status(record, clause, text, supersession)
            locator = f"p{record['page']}" if record.get("page") is not None else f"b{record['block']}"
            clause_id = clause or f"para{unit_number}"
            chunk_id = (
                f"{Path(record['document']).stem}#{locator}#"
                f"{clause_id}#unit{unit_number}#part{part_number}"
            )
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "document": record["document"],
                    "page": record.get("page"),
                    "block": record.get("block"),
                    "clause": clause,
                    "unit": unit_number,
                    "part": part_number,
                    "issuer": metadata["issuer"],
                    "authority": authority,
                    "authority_rank": authority_rank,
                    "date": metadata["date"],
                    "status": status["status"],
                    "replaced_by": status["replaced_by"],
                    "amendment_id": status["amendment_id"],
                    "amended_by": status["amended_by"],
                    "topic": status["topic"],
                    "extraction": record["extraction"],
                    "quality_flags": record.get("quality_flags", []),
                    "text": text,
                    "word_count": word_count(text),
                }
            )
    return chunks


def main() -> None:
    repository_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Create clause-level source chunks.")
    parser.add_argument(
        "--input",
        type=Path,
        default=repository_root / "data" / "index" / "clean_pages.jsonl",
    )
    parser.add_argument(
        "--supersession",
        type=Path,
        default=repository_root / "data" / "supersession.yaml",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repository_root / "data" / "index" / "chunks.jsonl",
    )
    parser.add_argument("--max-words", type=int, default=350)
    args = parser.parse_args()
    if args.max_words <= 0:
        parser.error("--max-words must be greater than zero")

    supersession = yaml.safe_load(args.supersession.read_text(encoding="utf-8"))
    chunks: list[dict[str, Any]] = []
    for line in args.input.read_text(encoding="utf-8").splitlines():
        chunks.extend(chunk_record(json.loads(line), supersession, args.max_words))

    if len({chunk["chunk_id"] for chunk in chunks}) != len(chunks):
        raise ValueError("Chunk IDs are not unique")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="\n") as output:
        for chunk in chunks:
            output.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    temporary_path.replace(args.output)

    counts: dict[str, int] = {}
    for chunk in chunks:
        counts[chunk["status"]] = counts.get(chunk["status"], 0) + 1
    report = {
        "chunks": len(chunks),
        "status_counts": counts,
        "max_words": args.max_words,
        "largest_chunk_words": max(chunk["word_count"] for chunk in chunks),
    }
    report_path = args.output.parent / "chunk_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Wrote {args.output}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
