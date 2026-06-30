from __future__ import annotations

"""Module 2: Hybrid Search — BM25 (Vietnamese) + Dense + RRF."""

import hashlib
import math
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (QDRANT_HOST, QDRANT_PORT, COLLECTION_NAME, EMBEDDING_MODEL,
                    EMBEDDING_DIM, BM25_TOP_K, DENSE_TOP_K, HYBRID_TOP_K)


@dataclass
class SearchResult:
    text: str
    score: float
    metadata: dict
    method: str  # "bm25", "dense", "hybrid"


def segment_vietnamese(text: str) -> str:
    """Segment Vietnamese text into words."""
    try:
        from underthesea import word_tokenize

        return word_tokenize(text, format="text").replace("_", " ")
    except Exception:
        return text


class BM25Search:
    def __init__(self):
        self.corpus_tokens = []
        self.documents = []
        self.bm25 = None

    def index(self, chunks: list[dict]) -> None:
        """Build BM25 index from chunks."""
        self.documents = list(chunks)
        self.corpus_tokens = [
            segment_vietnamese(chunk.get("text", "")).lower().split()
            for chunk in self.documents
        ]
        if not self.corpus_tokens:
            self.bm25 = None
            return
        try:
            from rank_bm25 import BM25Okapi

            self.bm25 = BM25Okapi(self.corpus_tokens)
        except ImportError:
            self.bm25 = _SimpleBM25(self.corpus_tokens)

    def search(self, query: str, top_k: int = BM25_TOP_K) -> list[SearchResult]:
        """Search using BM25."""
        if self.bm25 is None or top_k <= 0:
            return []
        tokenized_query = segment_vietnamese(query).lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = sorted(
            range(len(scores)), key=lambda index: float(scores[index]), reverse=True,
        )
        return [
            SearchResult(
                text=self.documents[index]["text"],
                score=float(scores[index]),
                metadata=dict(self.documents[index].get("metadata", {})),
                method="bm25",
            )
            for index in top_indices[:top_k]
            if float(scores[index]) > 0
        ]


class DenseSearch:
    def __init__(self):
        try:
            from qdrant_client import QdrantClient

            self.client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        except Exception:
            self.client = None
        self._encoder = None
        self._encoder_failed = False
        self._memory_collections: dict[str, tuple[list[dict], object]] = {}
        self._qdrant_collections: set[str] = set()

    def _get_encoder(self):
        if self._encoder is None and not self._encoder_failed:
            allow_downloads = os.getenv("RAG_ALLOW_MODEL_DOWNLOADS", "").lower() in {
                "1", "true", "yes",
            }
            try:
                from sentence_transformers import SentenceTransformer

                self._encoder = SentenceTransformer(
                    EMBEDDING_MODEL,
                    local_files_only=not allow_downloads,
                )
            except Exception as exc:
                self._encoder_failed = True
                print(f"  Dense model unavailable; using hashing fallback: {exc}")
        return self._encoder

    def _encode(self, texts: list[str] | str):
        is_single = isinstance(texts, str)
        values = [texts] if is_single else texts
        encoder = self._get_encoder()
        if encoder is not None:
            encoded = encoder.encode(values, show_progress_bar=False)
            vectors = encoded.tolist() if hasattr(encoded, "tolist") else list(encoded)
        else:
            vectors = [_hashing_embedding(text) for text in values]
        return vectors[0] if is_single else vectors

    def index(self, chunks: list[dict], collection: str = COLLECTION_NAME) -> None:
        """Index chunks into Qdrant."""
        documents = list(chunks)
        texts = [chunk.get("text", "") for chunk in documents]
        if not texts:
            self._memory_collections[collection] = ([], [])
            return
        vectors = self._encode(texts)
        self._memory_collections[collection] = (documents, vectors)

        try:
            if self.client is None:
                raise RuntimeError("qdrant-client is not installed")
            from qdrant_client.models import Distance, PointStruct, VectorParams

            self.client.recreate_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
            )
            points = []
            for index, (chunk, vector) in enumerate(zip(documents, vectors)):
                metadata = dict(chunk.get("metadata", {}))
                payload = {**metadata, "metadata": metadata, "text": chunk.get("text", "")}
                points.append(PointStruct(id=index, vector=list(vector), payload=payload))
            self.client.upsert(collection_name=collection, points=points, wait=True)
            self._qdrant_collections.add(collection)
        except Exception as exc:
            self._qdrant_collections.discard(collection)
            print(f"  Qdrant unavailable; dense search will run in memory: {exc}")

    def search(self, query: str, top_k: int = DENSE_TOP_K, collection: str = COLLECTION_NAME) -> list[SearchResult]:
        """Search using dense vectors."""
        if top_k <= 0:
            return []
        query_vector = self._encode(query)
        if self.client is not None and collection in self._qdrant_collections:
            try:
                response = self.client.query_points(
                    collection_name=collection,
                    query=list(query_vector),
                    limit=top_k,
                )
                return [
                    SearchResult(
                        text=(point.payload or {}).get("text", ""),
                        score=float(point.score),
                        metadata=dict((point.payload or {}).get("metadata", {})),
                        method="dense",
                    )
                    for point in response.points
                ]
            except Exception as exc:
                print(f"  Qdrant query failed; using in-memory search: {exc}")

        documents, vectors = self._memory_collections.get(collection, ([], []))
        if not documents:
            return []
        query_norm = math.sqrt(sum(value * value for value in query_vector)) or 1.0
        scores = []
        for vector in vectors:
            vector_norm = math.sqrt(sum(value * value for value in vector)) or 1.0
            scores.append(
                sum(left * right for left, right in zip(vector, query_vector))
                / (vector_norm * query_norm)
            )
        indices = sorted(range(len(scores)), key=lambda index: float(scores[index]), reverse=True)
        return [
            SearchResult(
                text=documents[index].get("text", ""),
                score=float(scores[index]),
                metadata=dict(documents[index].get("metadata", {})),
                method="dense",
            )
            for index in indices[:top_k]
        ]


def reciprocal_rank_fusion(results_list: list[list[SearchResult]], k: int = 60,
                           top_k: int = HYBRID_TOP_K) -> list[SearchResult]:
    """Merge ranked lists using RRF: score(d) = Σ 1/(k + rank)."""
    if k < 0:
        raise ValueError("k must be non-negative")
    fused: dict[str, dict] = {}
    for result_list in results_list:
        for rank, result in enumerate(result_list):
            entry = fused.setdefault(result.text, {"score": 0.0, "result": result})
            entry["score"] += 1.0 / (k + rank + 1)
    ranked = sorted(fused.values(), key=lambda item: item["score"], reverse=True)
    return [
        SearchResult(
            text=item["result"].text,
            score=float(item["score"]),
            metadata=dict(item["result"].metadata),
            method="hybrid",
        )
        for item in ranked[:max(top_k, 0)]
    ]


def _hashing_embedding(text: str) -> list[float]:
    """Deterministic local embedding used only when the configured model is absent."""
    vector = [0.0] * EMBEDDING_DIM
    tokens = re.findall(r"\w+", segment_vietnamese(text).lower(), flags=re.UNICODE)
    features = tokens + [f"{a}::{b}" for a, b in zip(tokens, tokens[1:])]
    for feature in features:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest, "little") % EMBEDDING_DIM
        vector[bucket] += 1.0
    norm = math.sqrt(sum(value * value for value in vector))
    if norm:
        vector = [value / norm for value in vector]
    return vector


class _SimpleBM25:
    """Dependency-free Okapi BM25 fallback matching rank_bm25's public method."""

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self.avgdl = sum(map(len, corpus)) / max(len(corpus), 1)
        document_frequency = Counter()
        for document in corpus:
            document_frequency.update(set(document))
        size = len(corpus)
        self.idf = {
            token: math.log(1 + (size - frequency + 0.5) / (frequency + 0.5))
            for token, frequency in document_frequency.items()
        }

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        scores = []
        for document in self.corpus:
            frequencies = Counter(document)
            score = 0.0
            for token in query_tokens:
                frequency = frequencies.get(token, 0)
                if not frequency:
                    continue
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * len(document) / max(self.avgdl, 1e-9)
                )
                score += self.idf.get(token, 0.0) * frequency * (self.k1 + 1) / denominator
            scores.append(score)
        return scores


class HybridSearch:
    """Combines BM25 + Dense + RRF. (Đã implement sẵn — dùng classes ở trên)"""
    def __init__(self):
        self.bm25 = BM25Search()
        self.dense = DenseSearch()

    def index(self, chunks: list[dict]) -> None:
        self.bm25.index(chunks)
        self.dense.index(chunks)

    def search(self, query: str, top_k: int = HYBRID_TOP_K) -> list[SearchResult]:
        bm25_results = self.bm25.search(query, top_k=BM25_TOP_K)
        dense_results = self.dense.search(query, top_k=DENSE_TOP_K)
        return reciprocal_rank_fusion([bm25_results, dense_results], top_k=top_k)


if __name__ == "__main__":
    print(f"Original:  Nhân viên được nghỉ phép năm")
    print(f"Segmented: {segment_vietnamese('Nhân viên được nghỉ phép năm')}")
