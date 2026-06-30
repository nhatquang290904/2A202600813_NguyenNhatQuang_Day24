from __future__ import annotations

"""Production RAG Pipeline — Bài tập NHÓM: ghép M1+M2+M3+M4."""

import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.m1_chunking import load_documents, chunk_hierarchical
from src.m2_search import HybridSearch
from src.m3_rerank import CrossEncoderReranker
from src.m4_eval import (
    load_test_set,
    evaluate_ragas,
    offline_eval,
    failure_analysis,
    save_report,
)
from src.m5_enrichment import enrich_chunks
from config import (
    GENERATION_MAX_TOKENS,
    LLM_API_KEY,
    LLM_MODEL,
    RERANK_TOP_K,
    create_llm_client,
)


LATENCY = {
    "chunking_seconds": 0.0,
    "enrichment_seconds": 0.0,
    "indexing_seconds": 0.0,
    "search_seconds": 0.0,
    "reranking_seconds": 0.0,
    "generation_seconds": 0.0,
    "evaluation_seconds": 0.0,
}


def build_pipeline():
    """Build production RAG pipeline."""
    print("=" * 60)
    print("PRODUCTION RAG PIPELINE")
    print("=" * 60, flush=True)

    # Step 1: Load & Chunk (M1)
    t0 = time.perf_counter()
    print("\n[1/4] Chunking documents...", flush=True)
    docs = load_documents()
    all_chunks = []
    for doc in docs:
        parents, children = chunk_hierarchical(doc["text"], metadata=doc["metadata"])
        parent_texts = {parent.parent_id: parent.text for parent in parents}
        for child in children:
            all_chunks.append({
                "text": child.text,
                "metadata": {
                    **child.metadata,
                    "parent_id": child.parent_id,
                    "parent_text": parent_texts.get(child.parent_id, child.text),
                },
            })
    LATENCY["chunking_seconds"] = time.perf_counter() - t0
    print(f"  ✓ {len(all_chunks)} chunks from {len(docs)} documents ({LATENCY['chunking_seconds']:.1f}s)", flush=True)

    # Step 2: Enrichment (M5)
    t0 = time.perf_counter()
    print(f"\n[2/4] Enriching {len(all_chunks)} chunks (M5, 1 API call/chunk)...", flush=True)
    enriched = enrich_chunks(all_chunks)
    if enriched:
        all_chunks = [{"text": e.enriched_text, "metadata": e.auto_metadata} for e in enriched]
        LATENCY["enrichment_seconds"] = time.perf_counter() - t0
        print(f"  ✓ Enriched {len(enriched)} chunks ({LATENCY['enrichment_seconds']:.1f}s)", flush=True)
    else:
        print("  ⚠️  M5 not implemented — using raw chunks", flush=True)

    # Step 3: Index (M2)
    t0 = time.perf_counter()
    print(f"\n[3/4] Indexing {len(all_chunks)} chunks (BM25 + Dense)...", flush=True)
    search = HybridSearch()
    search.index(all_chunks)
    LATENCY["indexing_seconds"] = time.perf_counter() - t0
    print(f"  ✓ Indexed ({LATENCY['indexing_seconds']:.1f}s)", flush=True)

    # Step 4: Reranker (M3)
    t0 = time.perf_counter()
    print("\n[4/4] Loading reranker...", flush=True)
    reranker = CrossEncoderReranker()
    print(f"  ✓ Reranker ready ({time.perf_counter()-t0:.1f}s; lazy model load)", flush=True)

    return search, reranker


def run_query(query: str, search: HybridSearch, reranker: CrossEncoderReranker) -> tuple[str, list[str]]:
    """Run single query through pipeline."""
    started = time.perf_counter()
    results = search.search(query)
    LATENCY["search_seconds"] += time.perf_counter() - started
    docs = [{"text": r.text, "score": r.score, "metadata": r.metadata} for r in results]
    started = time.perf_counter()
    reranked = reranker.rerank(query, docs, top_k=RERANK_TOP_K)
    LATENCY["reranking_seconds"] += time.perf_counter() - started
    selected = reranked if reranked else results[:3]
    contexts = []
    for result in selected:
        context = result.metadata.get("parent_text", result.text)
        if context not in contexts:
            contexts.append(context)

    started = time.perf_counter()
    if LLM_API_KEY and contexts:
        try:
            client = create_llm_client()
            context_str = "\n\n".join(contexts)
            resp = client.chat.completions.create(model=LLM_MODEL, messages=[
                {"role": "system", "content": "Trả lời CHỈ dựa trên context. Nếu không có → nói 'Không tìm thấy.'"},
                {"role": "user", "content": f"Context:\n{context_str}\n\nCâu hỏi: {query}"},
            ], max_tokens=GENERATION_MAX_TOKENS)
            answer = resp.choices[0].message.content
        except Exception as e:
            print(f"  ⚠️  LLM generation failed: {e}", flush=True)
            answer = contexts[0]
    else:
        answer = _extractive_answer(query, contexts)
    LATENCY["generation_seconds"] += time.perf_counter() - started
    return answer, contexts


def _extractive_answer(query: str, contexts: list[str]) -> str:
    """Select grounded evidence sentences when no generation API is available."""
    if not contexts:
        return "Không tìm thấy thông tin."
    import re
    from src.m3_rerank import _lexical_score

    candidates = []
    for context_index, context in enumerate(contexts):
        units = [
            unit.strip()
            for unit in re.split(r"(?<=[.!?])\s+|\n+", context)
            if unit.strip() and not re.fullmatch(r"[-|\s:]+", unit)
        ]
        for unit_index, unit in enumerate(units):
            score = _lexical_score(query, unit)
            candidates.append((score, -context_index, -unit_index, unit))
    candidates.sort(reverse=True)
    selected = []
    for score, _, _, unit in candidates:
        if score <= 0 and selected:
            continue
        if unit not in selected:
            selected.append(unit)
        if len(selected) == 4:
            break
    return " ".join(selected) if selected else contexts[0]


def evaluate_pipeline(search: HybridSearch, reranker: CrossEncoderReranker):
    """Run evaluation on test set."""
    test_set = load_test_set()
    print(f"\n[Eval] Running {len(test_set)} queries...", flush=True)
    questions, answers, all_contexts, ground_truths = [], [], [], []

    for i, item in enumerate(test_set):
        answer, contexts = run_query(item["question"], search, reranker)
        questions.append(item["question"])
        answers.append(answer)
        all_contexts.append(contexts)
        ground_truths.append(item["ground_truth"])
        print(f"  [{i+1}/{len(test_set)}] {item['question'][:50]}...", flush=True)

    t0 = time.perf_counter()
    print(f"\n[Eval] Running RAGAS (4 metrics × {len(test_set)} questions)...", flush=True)
    results = evaluate_ragas(questions, answers, all_contexts, ground_truths)
    LATENCY["evaluation_seconds"] = time.perf_counter() - t0
    print(f"  ✓ RAGAS done ({LATENCY['evaluation_seconds']:.1f}s)", flush=True)

    evaluated_items = results.get("per_question", [])
    if evaluated_items:
        results["evaluation_mode"] = "ragas"
        failures = failure_analysis(evaluated_items, bottom_n=5)
    else:
        # RAGAS / LLM API unavailable (e.g. out of credits) → fall back to the
        # offline proxy so the report still has comparable, non-zero aggregates.
        print("  ⚠️  RAGAS unavailable — using offline lexical proxy for scores.")
        results = offline_eval(questions, answers, all_contexts, ground_truths)
        results["evaluation_mode"] = "offline_lexical_proxy"
        results["offline_analyzed_questions"] = len(results.get("per_question", []))
        failures = failure_analysis(results["per_question"], bottom_n=5)
        for failure in failures:
            failure["evaluation_mode"] = "offline_lexical_proxy"

    print("\n" + "=" * 60)
    print(f"PRODUCTION RAG SCORES ({results.get('evaluation_mode')})")
    print("=" * 60)
    for m in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        s = results.get(m, 0)
        print(f"  {'✓' if s >= 0.75 else '✗'} {m}: {s:.4f}")

    save_report(results, failures)
    os.makedirs("reports", exist_ok=True)
    shutil.copyfile("ragas_report.json", os.path.join("reports", "ragas_report.json"))
    latency_report = {
        **LATENCY,
        "num_queries": len(test_set),
        "average_search_ms": LATENCY["search_seconds"] * 1000 / max(len(test_set), 1),
        "average_reranking_ms": LATENCY["reranking_seconds"] * 1000 / max(len(test_set), 1),
        "average_generation_ms": LATENCY["generation_seconds"] * 1000 / max(len(test_set), 1),
    }
    with open("latency_breakdown.json", "w", encoding="utf-8") as handle:
        json.dump(latency_report, handle, ensure_ascii=False, indent=2)
    shutil.copyfile("latency_breakdown.json", os.path.join("reports", "latency_breakdown.json"))
    print("Latency report saved to latency_breakdown.json")
    return results


if __name__ == "__main__":
    start = time.time()
    search, reranker = build_pipeline()
    evaluate_pipeline(search, reranker)
    print(f"\nTotal: {time.time() - start:.1f}s")
