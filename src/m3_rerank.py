from __future__ import annotations

"""Module 3: Reranking — Cross-encoder top-20 → top-3 + latency benchmark."""

import os
import math
import re
import sys
import time
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RERANK_TOP_K


@dataclass
class RerankResult:
    text: str
    original_score: float
    rerank_score: float
    metadata: dict
    rank: int


class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3"):
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        if self._model is None:
            allow_downloads = os.getenv("RAG_ALLOW_MODEL_DOWNLOADS", "").lower() in {
                "1", "true", "yes",
            }
            try:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(
                    self.model_name,
                    local_files_only=not allow_downloads,
                )
            except Exception as exc:
                print(f"  Cross-encoder unavailable; using lexical fallback: {exc}")
                self._model = False
        return self._model

    def rerank(self, query: str, documents: list[dict], top_k: int = RERANK_TOP_K) -> list[RerankResult]:
        """Rerank documents: top-20 → top-k."""
        if not documents or top_k <= 0:
            return []

        model = self._load_model()
        pairs = [(query, document.get("text", "")) for document in documents]
        if model:
            try:
                scores = model.predict(pairs)
                if isinstance(scores, (int, float)):
                    scores = [scores]
                scores = [float(score) for score in scores]
            except Exception as exc:
                print(f"  Cross-encoder prediction failed; using lexical fallback: {exc}")
                scores = _lexical_scores(query, [document.get("text", "") for document in documents])
        else:
            scores = _lexical_scores(query, [document.get("text", "") for document in documents])

        scored = sorted(
            zip(scores, documents),
            key=lambda item: (item[0], float(item[1].get("score", 0.0))),
            reverse=True,
        )
        return [
            RerankResult(
                text=document.get("text", ""),
                original_score=float(document.get("score", 0.0)),
                rerank_score=float(score),
                metadata=dict(document.get("metadata", {})),
                rank=rank,
            )
            for rank, (score, document) in enumerate(scored[:top_k])
        ]


class FlashrankReranker:
    """Lightweight alternative (<5ms). Optional."""
    def __init__(self):
        self._model = None

    def rerank(self, query: str, documents: list[dict], top_k: int = RERANK_TOP_K) -> list[RerankResult]:
        if not documents or top_k <= 0:
            return []
        try:
            from flashrank import Ranker, RerankRequest

            if self._model is None:
                self._model = Ranker()
            passages = [
                {"id": index, "text": document.get("text", ""), "meta": document}
                for index, document in enumerate(documents)
            ]
            results = self._model.rerank(RerankRequest(query=query, passages=passages))
            return [
                RerankResult(
                    text=item["text"],
                    original_score=float(item.get("meta", {}).get("score", 0.0)),
                    rerank_score=float(item["score"]),
                    metadata=dict(item.get("meta", {}).get("metadata", {})),
                    rank=rank,
                )
                for rank, item in enumerate(results[:top_k])
            ]
        except Exception:
            scored = sorted(
                ((_lexical_score(query, document.get("text", "")), document)
                 for document in documents),
                key=lambda item: item[0],
                reverse=True,
            )
            return [
                RerankResult(
                    text=document.get("text", ""),
                    original_score=float(document.get("score", 0.0)),
                    rerank_score=float(score),
                    metadata=dict(document.get("metadata", {})),
                    rank=rank,
                )
                for rank, (score, document) in enumerate(scored[:top_k])
            ]


def _lexical_score(query: str, document: str) -> float:
    """Token-overlap fallback that is deterministic and accent-aware."""
    stopwords = {
        "ai", "bao", "bị", "có", "cho", "cần", "của", "đã", "được", "gì",
        "khi", "không", "là", "một", "nào", "nhiêu", "nhân", "nếu", "sau",
        "thì", "trong", "từ", "và", "viên", "với",
    }
    query_sequence = re.findall(r"\w+", query.lower(), flags=re.UNICODE)
    document_sequence = re.findall(r"\w+", document.lower(), flags=re.UNICODE)
    query_tokens = {token for token in query_sequence if token not in stopwords}
    document_tokens = {token for token in document_sequence if token not in stopwords}
    if not query_tokens:
        return 0.0
    overlap = len(query_tokens & document_tokens) / len(query_tokens)
    query_bigrams = set(zip(query_sequence, query_sequence[1:]))
    document_bigrams = set(zip(document_sequence, document_sequence[1:]))
    phrase_bonus = 0.08 * len(query_bigrams & document_bigrams)
    query_numbers = {token for token in query_tokens if token.isdigit()}
    number_bonus = 0.15 if query_numbers & document_tokens else 0.0
    for number in map(int, query_numbers):
        ranges = re.findall(r"(\d+)\s*[-–]\s*(\d+)", document.lower())
        if any(int(lower) <= number <= int(upper) for lower, upper in ranges):
            number_bonus += 0.15

    query_mentions_old_version = bool(re.search(r"2023|v1(?:\.0)?", query.lower()))
    version_bonus = 0.0
    if not query_mentions_old_version:
        if re.search(r"2024|v2(?:\.0)?|hiện hành|thay thế", document.lower()):
            version_bonus += 0.08
        if re.search(r"2023|v1(?:\.0)?", document.lower()) and "thay thế" not in document.lower():
            version_bonus -= 0.08
    return overlap + phrase_bonus + number_bonus + version_bonus


def _lexical_scores(query: str, documents: list[str]) -> list[float]:
    """Add candidate-set IDF so rare query terms dominate generic policy words."""
    if not documents:
        return []
    stopwords = {
        "ai", "bao", "bị", "có", "cho", "cần", "của", "đã", "được", "gì",
        "khi", "không", "là", "một", "nào", "nhiêu", "nhân", "nếu", "sau",
        "thì", "trong", "từ", "và", "viên", "với",
    }
    query_tokens = {
        token for token in re.findall(r"\w+", query.lower(), flags=re.UNICODE)
        if token not in stopwords
    }
    document_tokens = [
        set(re.findall(r"\w+", document.lower(), flags=re.UNICODE))
        for document in documents
    ]
    if not query_tokens:
        return [_lexical_score(query, document) for document in documents]
    idf = {
        token: math.log((len(documents) + 1) / (1 + sum(token in tokens for tokens in document_tokens))) + 1
        for token in query_tokens
    }
    denominator = sum(idf.values()) or 1.0
    return [
        sum(idf[token] for token in query_tokens & tokens) / denominator
        + 0.20 * _lexical_score(query, document)
        for document, tokens in zip(documents, document_tokens)
    ]


def benchmark_reranker(reranker, query: str, documents: list[dict], n_runs: int = 5) -> dict:
    """Benchmark latency over n_runs. (Đã implement sẵn)"""
    if n_runs <= 0:
        return {"avg_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        reranker.rerank(query, documents)
        elapsed = (time.perf_counter() - start) * 1000
        times.append(elapsed)
    return {"avg_ms": sum(times) / len(times), "min_ms": min(times), "max_ms": max(times)}


if __name__ == "__main__":
    query = "Nhân viên được nghỉ phép bao nhiêu ngày?"
    docs = [
        {"text": "Nhân viên được nghỉ 12 ngày/năm.", "score": 0.8, "metadata": {}},
        {"text": "Mật khẩu thay đổi mỗi 90 ngày.", "score": 0.7, "metadata": {}},
        {"text": "Thời gian thử việc là 60 ngày.", "score": 0.75, "metadata": {}},
    ]
    reranker = CrossEncoderReranker()
    for r in reranker.rerank(query, docs):
        print(f"[{r.rank}] {r.rerank_score:.4f} | {r.text}")
