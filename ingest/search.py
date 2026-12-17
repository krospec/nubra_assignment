from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

TOKEN_RE = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.casefold())


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    rank_constant: int = 60,
) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (
                rank_constant + rank
            )
    return scores


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class HybridSearch:
    def __init__(
        self,
        index_directory: Path,
        search_config_path: Path,
        *,
        include_non_current: bool = False,
        use_reranker: bool = True,
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ) -> None:
        self.index_directory = index_directory
        chunks_path = index_directory / "chunks.jsonl"
        self.chunks = read_jsonl(chunks_path)
        token_corpus: list[list[str]] = json.loads(
            (index_directory / "bm25_tokens.json").read_text(encoding="utf-8")
        )
        self.embeddings = np.load(
            index_directory / "embeddings.npy",
            allow_pickle=False,
        )
        self.manifest = json.loads(
            (index_directory / "index_manifest.json").read_text(encoding="utf-8")
        )
        config = yaml.safe_load(search_config_path.read_text(encoding="utf-8"))
        embedding_config = config["embedding"]
        if self.manifest["embedding_model"] != embedding_config["model"]:
            raise ValueError("Search model does not match the model used to build the index")
        if self.manifest["embedding_revision"] != embedding_config["revision"]:
            raise ValueError("Search model revision does not match the built index")
        if self.manifest["query_prefix"] != embedding_config["query_prefix"]:
            raise ValueError("Search query prefix does not match the built index")

        chunks_digest = hashlib.sha256(chunks_path.read_bytes()).hexdigest()
        if chunks_digest != self.manifest["chunk_file_sha256"]:
            raise ValueError("Index chunks do not match the embedding manifest")
        if len(token_corpus) != len(self.chunks):
            raise ValueError("BM25 corpus and chunk metadata have different lengths")
        if self.embeddings.shape != (
            len(self.chunks),
            self.manifest["embedding_dimension"],
        ):
            raise ValueError("Embedding matrix shape does not match the index manifest")
        if len(self.chunks) != self.manifest["chunk_count"]:
            raise ValueError("Chunk count does not match the index manifest")

        self.bm25 = BM25Okapi(token_corpus)
        self.query_prefix = str(embedding_config["query_prefix"])
        self.model = SentenceTransformer(
            str(embedding_config["model"]),
            revision=str(embedding_config["revision"]),
            device=str(embedding_config["device"]),
        )
        self.include_non_current = include_non_current
        self.allowed_indices = [
            index
            for index, chunk in enumerate(self.chunks)
            if include_non_current or chunk["status"] == "current"
        ]
        # Optional cross-encoder reranker for precision
        self.reranker: Optional[CrossEncoder] = None
        if use_reranker:
            try:
                self.reranker = CrossEncoder(reranker_model, max_length=512)
            except Exception:
                self.reranker = None  # Fail gracefully if reranker can't load

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        candidate_k: int = 40,
    ) -> list[dict[str, Any]]:
        if not query.strip():
            raise ValueError("Search query must not be empty")
        if top_k <= 0 or candidate_k <= 0:
            raise ValueError("top_k and candidate_k must be greater than zero")

        query_tokens = tokenize(query)
        if not query_tokens:
            raise ValueError("Search query contains no searchable terms")

        candidate_count = max(top_k, candidate_k)
        bm25_scores = self.bm25.get_scores(query_tokens)
        bm25_indices = sorted(
            self.allowed_indices,
            key=lambda index: (-bm25_scores[index], self.chunks[index]["chunk_id"]),
        )[:candidate_count]

        query_vector = self.model.encode(
            self.query_prefix + query.strip(),
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        vector_scores = self.embeddings @ np.asarray(query_vector, dtype=np.float32)
        vector_indices = sorted(
            self.allowed_indices,
            key=lambda index: (-float(vector_scores[index]), self.chunks[index]["chunk_id"]),
        )[:candidate_count]

        rrf_scores = reciprocal_rank_fusion(
            [
                [self.chunks[index]["chunk_id"] for index in bm25_indices],
                [self.chunks[index]["chunk_id"] for index in vector_indices],
            ]
        )
        by_id = {chunk["chunk_id"]: chunk for chunk in self.chunks}
        ordered_ids = sorted(
            rrf_scores,
            key=lambda chunk_id: (
                -rrf_scores[chunk_id],
                by_id[chunk_id]["authority_rank"],
                chunk_id,
            ),
        )

        # Rerank top candidates with cross-encoder if available
        if self.reranker is not None and len(ordered_ids) > 1:
            top_candidates = ordered_ids[:min(candidate_k * 2, len(ordered_ids))]
            pairs = [(query, by_id[cid]["text"][:500]) for cid in top_candidates]
            try:
                rerank_scores = self.reranker.predict(pairs)
                reranked = sorted(
                    zip(top_candidates, rerank_scores),
                    key=lambda x: -x[1],
                )
                ordered_ids = [cid for cid, _ in reranked]
            except Exception:
                pass  # Fall back to RRF ordering

        return [
            {**by_id[chunk_id], "rrf_score": rrf_scores.get(chunk_id, 0.0)}
            for chunk_id in ordered_ids[:top_k]
        ]
