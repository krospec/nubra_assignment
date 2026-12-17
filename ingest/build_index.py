from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sentence_transformers import SentenceTransformer


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def tokenize(text: str) -> list[str]:
    result: list[str] = []
    current: list[str] = []
    for character in text.casefold():
        if character.isalnum() or character in {"'", "-"}:
            current.append(character)
        elif current:
            result.append("".join(current))
            current = []
    if current:
        result.append("".join(current))
    return result


def write_json(path: Path, value: object) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def build_index(
    chunks_path: Path,
    search_config_path: Path,
    output_directory: Path,
) -> dict[str, Any]:
    chunks = read_jsonl(chunks_path)
    if not chunks:
        raise ValueError(f"No chunks found in {chunks_path}")
    chunk_ids = [str(chunk["chunk_id"]) for chunk in chunks]
    if len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError("Chunk IDs must be unique before indexing")

    config = yaml.safe_load(search_config_path.read_text(encoding="utf-8"))
    embedding_config = config["embedding"]
    model_name = str(embedding_config["model"])
    revision = str(embedding_config["revision"])
    batch_size = int(embedding_config["batch_size"])
    device = str(embedding_config["device"])
    if batch_size <= 0:
        raise ValueError("Embedding batch_size must be greater than zero")

    token_corpus = [tokenize(str(chunk["text"])) for chunk in chunks]
    if any(not tokens for tokens in token_corpus):
        raise ValueError("Every chunk must contain searchable text")

    model = SentenceTransformer(model_name, revision=revision, device=device)
    embeddings = model.encode(
        [str(chunk["text"]) for chunk in chunks],
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
        raise ValueError(
            f"Unexpected embedding shape {embeddings.shape} for {len(chunks)} chunks"
        )

    output_directory.mkdir(parents=True, exist_ok=True)
    tokens_path = output_directory / "bm25_tokens.json"
    write_json(tokens_path, token_corpus)

    embeddings_path = output_directory / "embeddings.npy"
    temporary_embeddings_path = output_directory / "embeddings.npy.tmp"
    with temporary_embeddings_path.open("wb") as file:
        np.save(file, embeddings, allow_pickle=False)
    temporary_embeddings_path.replace(embeddings_path)

    digest = hashlib.sha256(chunks_path.read_bytes()).hexdigest()
    status_counts = Counter(str(chunk["status"]) for chunk in chunks)
    manifest = {
        "chunk_count": len(chunks),
        "embedding_dimension": int(embeddings.shape[1]),
        "embedding_model": model_name,
        "embedding_revision": revision,
        "embedding_device": device,
        "query_prefix": str(embedding_config["query_prefix"]),
        "normalized_embeddings": True,
        "chunk_file_sha256": digest,
        "status_counts": dict(status_counts),
    }
    write_json(output_directory / "index_manifest.json", manifest)
    return manifest


def main() -> None:
    repository_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Build the BM25 and local-embedding index.")
    parser.add_argument(
        "--chunks",
        type=Path,
        default=repository_root / "data" / "index" / "chunks.jsonl",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=repository_root / "config" / "search.yaml",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repository_root / "data" / "index",
    )
    args = parser.parse_args()

    manifest = build_index(args.chunks, args.config, args.output)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
