from __future__ import annotations

import hashlib
import json
import re
import threading
from pathlib import Path
from typing import Any, Optional, Sequence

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


def authority_weighted_score(score: float, authority_rank: int) -> float:
    clamped = min(max(int(authority_rank), 1), 3)
    return score * (1.0 + 0.02 * (3 - clamped))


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
        allowed_statuses: set[str] | None = None,
        use_reranker: bool = False,
    ) -> None:
        self.index_directory = index_directory
        chunks_path = index_directory / "chunks.jsonl"
        self.chunks = read_jsonl(chunks_path)
        self._chunks_by_id = {chunk["chunk_id"]: chunk for chunk in self.chunks}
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
        if allowed_statuses is not None:
            self.allowed_statuses: set[str] | None = set(allowed_statuses)
        elif include_non_current:
            self.allowed_statuses = None
        else:
            self.allowed_statuses = {"current"}
        self.allowed_indices = [
            index
            for index, chunk in enumerate(self.chunks)
            if self.allowed_statuses is None or chunk["status"] in self.allowed_statuses
        ]
        self._infer_lock = threading.Lock()
        self.reranker: Optional[CrossEncoder] = None
        if use_reranker:
            reranker_config = config.get("reranker")
            if not isinstance(reranker_config, dict):
                raise ValueError("Search configuration requires a reranker mapping")
            reranker_model = reranker_config.get("model")
            reranker_revision = reranker_config.get("revision")
            if not isinstance(reranker_model, str) or not isinstance(reranker_revision, str):
                raise ValueError("Reranker configuration requires model and revision")
            self.reranker = CrossEncoder(
                reranker_model,
                max_length=512,
                device=str(embedding_config["device"]),
                revision=reranker_revision,
            )

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        candidate_k: int = 40,
    ) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query must not be empty")
        if not tokenize(query):
            raise ValueError("Search query contains no searchable terms")
        results = self.search_batch(
            [query],
            top_k=top_k,
            candidate_k=candidate_k,
        )
        return results[0]

    def search_batch(
        self,
        queries: Sequence[str],
        *,
        top_k: int = 10,
        candidate_k: int = 40,
    ) -> list[list[dict[str, Any]]]:
        if top_k <= 0 or candidate_k <= 0:
            raise ValueError("top_k and candidate_k must be greater than zero")

        valid_queries = [
            (query.strip(), tokenize(query))
            for query in queries
            if isinstance(query, str) and query.strip() and tokenize(query)
        ]
        if not valid_queries:
            return []
        if not self.allowed_indices:
            return [[] for _ in valid_queries]

        with self._infer_lock:
            query_vectors = self.model.encode(
                [self.query_prefix + query for query, _ in valid_queries],
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
        query_matrix = np.atleast_2d(np.asarray(query_vectors, dtype=np.float32))
        vector_scores = self.embeddings @ query_matrix.T
        candidate_count = max(top_k, candidate_k)
        by_id = self._chunks_by_id
        results: list[list[dict[str, Any]]] = []

        for query_index, (query, query_tokens) in enumerate(valid_queries):
            bm25_scores = self.bm25.get_scores(query_tokens)
            bm25_indices = sorted(
                self.allowed_indices,
                key=lambda index: (
                    -float(bm25_scores[index]),
                    self.chunks[index]["chunk_id"],
                ),
            )[:candidate_count]
            vector_indices = sorted(
                self.allowed_indices,
                key=lambda index: (
                    -float(vector_scores[index, query_index]),
                    self.chunks[index]["chunk_id"],
                ),
            )[:candidate_count]

            rankings = [
                [self.chunks[index]["chunk_id"] for index in bm25_indices],
                [self.chunks[index]["chunk_id"] for index in vector_indices],
            ]
            rrf_scores = reciprocal_rank_fusion(rankings)
            ordered_ids = sorted(
                rrf_scores,
                key=lambda chunk_id: (
                    -authority_weighted_score(
                        rrf_scores[chunk_id],
                        int(by_id[chunk_id]["authority_rank"]),
                    ),
                    chunk_id,
                ),
            )

            if self.reranker is not None and len(ordered_ids) > 1:
                reranker_candidates = ordered_ids[: min(candidate_k * 2, len(ordered_ids))]
                pairs = [
                    (query, by_id[chunk_id]["text"][:1500])
                    for chunk_id in reranker_candidates
                ]
                with self._infer_lock:
                    rerank_scores = self.reranker.predict(pairs)
                reranked = sorted(
                    zip(reranker_candidates, rerank_scores),
                    key=lambda pair: (-float(pair[1]), pair[0]),
                )
                rankings.append([chunk_id for chunk_id, _ in reranked])
                rrf_scores = reciprocal_rank_fusion(rankings)
                ordered_ids = sorted(
                    rrf_scores,
                    key=lambda chunk_id: (
                        -authority_weighted_score(
                            rrf_scores[chunk_id],
                            int(by_id[chunk_id]["authority_rank"]),
                        ),
                        chunk_id,
                    ),
                )

            results.append(
                [
                    {**by_id[chunk_id], "rrf_score": rrf_scores[chunk_id]}
                    for chunk_id in ordered_ids[:top_k]
                ]
            )
        return results