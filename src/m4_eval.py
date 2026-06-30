from __future__ import annotations

"""Module 4: RAGAS Evaluation — 4 metrics + failure analysis."""

import json
import math
import os
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TEST_SET_PATH


@dataclass
class EvalResult:
    question: str
    answer: str
    contexts: list[str]
    ground_truth: str
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float


def load_test_set(path: str = TEST_SET_PATH) -> list[dict]:
    """Load test set from JSON. (Đã implement sẵn)"""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def evaluate_ragas(questions: list[str], answers: list[str],
                   contexts: list[list[str]], ground_truths: list[str]) -> dict:
    """Run RAGAS evaluation."""
    metric_names = (
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    )
    fallback = {**{name: 0.0 for name in metric_names}, "per_question": []}
    if not questions:
        return fallback
    if not (len(questions) == len(answers) == len(contexts) == len(ground_truths)):
        raise ValueError("questions, answers, contexts and ground_truths must have equal length")

    from config import (
        LLM_API_KEY,
        LLM_BASE_URL,
        LLM_MODEL,
        LLM_PROVIDER,
        RAGAS_EMBEDDING_MODEL,
        RAGAS_MAX_TOKENS,
    )
    if not LLM_API_KEY:
        print("  RAGAS skipped: no OpenRouter/OpenAI API key is configured.")
        return fallback

    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )

        dataset = Dataset.from_dict({
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        })
        evaluate_kwargs = {}
        if LLM_PROVIDER == "openrouter":
            from langchain_community.embeddings import HuggingFaceEmbeddings
            from langchain_openai import ChatOpenAI

            evaluate_kwargs["llm"] = ChatOpenAI(
                model=LLM_MODEL,
                openai_api_key=LLM_API_KEY,
                openai_api_base=LLM_BASE_URL,
                temperature=0,
                max_tokens=RAGAS_MAX_TOKENS,
            )
            evaluate_kwargs["embeddings"] = HuggingFaceEmbeddings(
                model_name=RAGAS_EMBEDDING_MODEL,
                encode_kwargs={"normalize_embeddings": True},
            )
        result = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
            **evaluate_kwargs,
        )
        frame = result.to_pandas()

        def score(value) -> float:
            try:
                number = float(value)
                return number if math.isfinite(number) else 0.0
            except (TypeError, ValueError):
                return 0.0

        per_question = [
            EvalResult(
                question=str(row["question"]),
                answer=str(row["answer"]),
                contexts=list(row["contexts"]),
                ground_truth=str(row["ground_truth"]),
                faithfulness=score(row.get("faithfulness")),
                answer_relevancy=score(row.get("answer_relevancy")),
                context_precision=score(row.get("context_precision")),
                context_recall=score(row.get("context_recall")),
            )
            for _, row in frame.iterrows()
        ]
        # When the LLM API is unavailable (e.g. OpenRouter out of credits → HTTP 402),
        # every RAGAS job fails and pandas yields NaN, which score() maps to 0.0.
        # Detect that "all-zero" signature and report unavailability so callers can
        # fall back to the offline proxy instead of saving a misleading all-zero report.
        if per_question and all(
            all(getattr(item, name) == 0.0 for name in metric_names)
            for item in per_question
        ):
            print("  RAGAS produced no usable scores (LLM API unavailable) — "
                  "falling back to offline proxy.")
            return fallback

        aggregate = {
            name: (
                sum(getattr(item, name) for item in per_question) / len(per_question)
                if per_question else 0.0
            )
            for name in metric_names
        }
        return {**aggregate, "per_question": per_question}
    except Exception as exc:
        print(f"  RAGAS evaluation failed: {exc}")
        return fallback


def offline_eval(questions: list[str], answers: list[str],
                 contexts: list[list[str]], ground_truths: list[str]) -> dict:
    """Lexical-proxy evaluation used when the LLM API / RAGAS is unavailable.

    Returns the same shape as evaluate_ragas (4 aggregate metrics + per_question
    list of EvalResult) so baseline and production stay directly comparable even
    with no API budget. These are transparent token-overlap proxies, NOT RAGAS.
    """
    metric_names = (
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    )
    per_question = offline_eval_results(questions, answers, contexts, ground_truths)
    aggregate = {
        name: (
            sum(getattr(item, name) for item in per_question) / len(per_question)
            if per_question else 0.0
        )
        for name in metric_names
    }
    return {**aggregate, "per_question": per_question}


def offline_eval_results(
    questions: list[str],
    answers: list[str],
    contexts: list[list[str]],
    ground_truths: list[str],
) -> list[EvalResult]:
    """Transparent token-overlap proxy for the 4 RAGAS metrics (no API needed)."""
    import re

    def tokens(value: str) -> set[str]:
        return {
            token for token in re.findall(r"\w+", value.lower(), flags=re.UNICODE)
            if len(token) > 2
        }

    rows = []
    for question, answer, context_list, ground_truth in zip(
        questions, answers, contexts, ground_truths,
    ):
        question_tokens = tokens(question)
        answer_tokens = tokens(answer)
        truth_tokens = tokens(ground_truth)
        context_token_sets = [tokens(context) for context in context_list]
        all_context_tokens = set().union(*context_token_sets) if context_token_sets else set()
        faithfulness = len(answer_tokens & all_context_tokens) / max(len(answer_tokens), 1)
        answer_relevancy = len(question_tokens & answer_tokens) / max(len(question_tokens), 1)
        context_precision = (
            sum(
                len(truth_tokens & context_tokens) / max(len(truth_tokens), 1) >= 0.2
                for context_tokens in context_token_sets
            ) / max(len(context_token_sets), 1)
        )
        context_recall = len(truth_tokens & all_context_tokens) / max(len(truth_tokens), 1)
        rows.append(EvalResult(
            question=question,
            answer=answer,
            contexts=context_list,
            ground_truth=ground_truth,
            faithfulness=faithfulness,
            answer_relevancy=answer_relevancy,
            context_precision=context_precision,
            context_recall=context_recall,
        ))
    return rows


def failure_analysis(eval_results: list[EvalResult], bottom_n: int = 10) -> list[dict]:
    """Analyze bottom-N worst questions using Diagnostic Tree."""
    diagnostic_tree = {
        "faithfulness": (
            "Generation hallucination: the answer is not fully supported by retrieved context.",
            "Tighten the grounded prompt, lower temperature, and require context citations.",
            "Generation -> unsupported claim -> grounding failure",
        ),
        "context_recall": (
            "Retrieval missed one or more chunks required by the reference answer.",
            "Improve chunking, BM25/query expansion, and retrieve a wider candidate set.",
            "Retrieval -> missing evidence -> recall failure",
        ),
        "context_precision": (
            "Retrieval returned too many irrelevant or superseded chunks.",
            "Strengthen reranking, metadata/version filters, and tune final top-k.",
            "Retrieval -> noisy evidence -> precision failure",
        ),
        "answer_relevancy": (
            "The generated answer does not directly address the question.",
            "Improve the prompt template and enforce a concise answer format.",
            "Generation -> intent mismatch -> relevancy failure",
        ),
    }
    metric_names = tuple(diagnostic_tree)
    analyzed = []
    for result in eval_results:
        scores = {name: float(getattr(result, name)) for name in metric_names}
        worst_metric = min(scores, key=scores.get)
        diagnosis, suggested_fix, path = diagnostic_tree[worst_metric]
        analyzed.append({
            "question": result.question,
            "ground_truth": result.ground_truth,
            "answer": result.answer,
            "contexts": result.contexts,
            "average_score": sum(scores.values()) / len(scores),
            "worst_metric": worst_metric,
            "score": scores[worst_metric],
            "diagnosis": diagnosis,
            "suggested_fix": suggested_fix,
            "diagnostic_path": path,
            "error_tree": path,
        })
    analyzed.sort(key=lambda item: item["average_score"])
    return analyzed[:max(bottom_n, 0)]


def save_report(results: dict, failures: list[dict], path: str = "ragas_report.json"):
    """Save evaluation report to JSON. (Đã implement sẵn)"""
    report = {
        "aggregate": {k: v for k, v in results.items() if k != "per_question"},
        "num_questions": len(results.get("per_question", [])),
        "failures": failures,
    }
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Report saved to {path}")


if __name__ == "__main__":
    test_set = load_test_set()
    print(f"Loaded {len(test_set)} test questions")
    print("Run pipeline.py first to generate answers, then call evaluate_ragas().")
