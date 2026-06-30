from __future__ import annotations

"""
Module 5: Enrichment Pipeline
==============================
Làm giàu chunks TRƯỚC khi embed: Summarize, HyQA, Contextual Prepend, Auto Metadata.

Test: pytest tests/test_m5.py
"""

import json
import os
import re
import sys
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import LLM_API_KEY, LLM_MODEL, create_llm_client


@dataclass
class EnrichedChunk:
    """Chunk đã được làm giàu."""
    original_text: str
    enriched_text: str
    summary: str
    hypothesis_questions: list[str]
    auto_metadata: dict
    method: str  # "contextual", "summary", "hyqa", "full"


# ─── Technique 1: Chunk Summarization ────────────────────


def summarize_chunk(text: str) -> str:
    """
    Tạo summary ngắn cho chunk.
    Embed summary thay vì (hoặc cùng với) raw chunk → giảm noise.
    """
    if LLM_API_KEY:
        try:
            response = _chat_completion(
                "Tóm tắt đoạn văn sau trong 2-3 câu ngắn gọn bằng tiếng Việt.",
                text,
                max_tokens=150,
            )
            if response:
                return response
        except Exception as exc:
            print(f"  OpenAI summarize failed; using extractive fallback: {exc}")
    return _extractive_summary(text)


# ─── Technique 2: Hypothesis Question-Answer (HyQA) ─────


def generate_hypothesis_questions(text: str, n_questions: int = 3) -> list[str]:
    """
    Generate câu hỏi mà chunk có thể trả lời.
    Index cả questions lẫn chunk → query match tốt hơn (bridge vocabulary gap).
    """
    if n_questions <= 0:
        return []
    if LLM_API_KEY:
        try:
            response = _chat_completion(
                f"Dựa trên đoạn văn, tạo {n_questions} câu hỏi mà đoạn văn có thể trả lời. "
                "Trả về mỗi câu hỏi trên một dòng, không giải thích.",
                text,
                max_tokens=200,
            )
            questions = [
                re.sub(r"^\s*\d+[.)-]?\s*", "", line).strip()
                for line in response.splitlines()
                if line.strip()
            ]
            if questions:
                return questions[:n_questions]
        except Exception as exc:
            print(f"  OpenAI HyQA failed; using local fallback: {exc}")

    return _local_hypothesis_questions(text, n_questions)


# ─── Technique 3: Contextual Prepend (Anthropic style) ──


def contextual_prepend(text: str, document_title: str = "") -> str:
    """
    Prepend context giải thích chunk nằm ở đâu trong document.
    Anthropic benchmark: giảm 49% retrieval failure (alone).
    """
    if LLM_API_KEY:
        try:
            context = _chat_completion(
                "Viết đúng một câu ngắn mô tả đoạn văn nằm ở đâu trong tài liệu và "
                "nói về chủ đề gì.",
                f"Tài liệu: {document_title}\n\nĐoạn văn:\n{text}",
                max_tokens=80,
            )
            if context:
                return f"{context}\n\n{text}"
        except Exception as exc:
            print(f"  OpenAI contextual failed; using local fallback: {exc}")
    title = document_title or "tài liệu nội bộ"
    topic = _infer_topic(text)
    return f"Trích từ {title}, nội dung nói về {topic}.\n\n{text}"


# ─── Technique 4: Auto Metadata Extraction ──────────────


def extract_metadata(text: str) -> dict:
    """
    LLM extract metadata tự động: topic, entities, date_range, category.
    """
    fallback = {"topic": "general", "entities": [], "category": "policy", "language": "vi"}
    if LLM_API_KEY:
        try:
            response = _chat_completion(
                'Trích xuất metadata và chỉ trả về JSON hợp lệ: {"topic": "...", '
                '"entities": ["..."], "category": "policy|hr|it|finance", '
                '"language": "vi|en"}.',
                text,
                max_tokens=150,
                json_mode=True,
            )
            parsed = _parse_json_object(response)
            return {**fallback, **parsed}
        except Exception as exc:
            print(f"  OpenAI metadata failed; using default metadata: {exc}")
    return fallback


# ─── Combined Single-Call Mode ───────────────────────────


def _enrich_single_call(text: str, source: str) -> dict:
    """Single LLM call to get summary + questions + context + metadata.

    ⚠️ Cost optimization: 1 API call thay vì 4 calls riêng lẻ.
    """
    fallback = {
        "summary": _extractive_summary(text),
        "questions": _local_hypothesis_questions(text, 3),
        "context": f"Trích từ {source or 'tài liệu nội bộ'}, nội dung nói về {_infer_topic(text)}.",
        "metadata": {"topic": "general", "entities": [], "category": "policy", "language": "vi"},
    }
    if not LLM_API_KEY:
        return fallback
    try:
        response = _chat_completion(
            "Phân tích đoạn văn và chỉ trả về JSON hợp lệ gồm các khóa: summary "
            "(2-3 câu), questions (3 câu hỏi), context (1 câu mô tả vị trí/chủ đề), "
            "metadata (topic, entities, category, language).",
            f"Tài liệu: {source}\n\nĐoạn văn:\n{text}",
            max_tokens=400,
            json_mode=True,
        )
        parsed = _parse_json_object(response)
        metadata = parsed.get("metadata")
        return {
            "summary": str(parsed.get("summary") or fallback["summary"]),
            "questions": parsed.get("questions") if isinstance(parsed.get("questions"), list) else fallback["questions"],
            "context": str(parsed.get("context") or fallback["context"]),
            "metadata": {**fallback["metadata"], **(metadata if isinstance(metadata, dict) else {})},
        }
    except Exception as exc:
        print(f"  Enrichment API failed; using local fallback: {exc}")
        return fallback


def _chat_completion(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    json_mode: bool = False,
) -> str:
    kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
    client = create_llm_client()
    if client is None:
        raise RuntimeError("No LLM API key is configured")
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=max_tokens,
        temperature=0,
        **kwargs,
    )
    return (response.choices[0].message.content or "").strip()


def _parse_json_object(value: str) -> dict:
    cleaned = value.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Enrichment response must be a JSON object")
    return parsed


def _extractive_summary(text: str) -> str:
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", text.strip())
        if sentence.strip()
    ]
    return " ".join(sentences[:2]) if sentences else text.strip()


def _local_hypothesis_questions(text: str, n_questions: int) -> list[str]:
    sentences = [
        sentence.strip().lstrip("#- ")
        for sentence in re.split(r"[.!?\n]+", text)
        if len(sentence.strip().lstrip("#- ")) > 10
    ]
    return [
        f"Thông tin nào được quy định về: {sentence}?"
        for sentence in sentences[:n_questions]
    ]


def _infer_topic(text: str) -> str:
    lowered = text.lower()
    topics = (
        (("nghỉ", "phép"), "chính sách nghỉ phép"),
        (("mật khẩu", "vpn", "bảo mật"), "an toàn và bảo mật thông tin"),
        (("lương", "thưởng", "phụ cấp"), "lương và phúc lợi"),
        (("đào tạo", "khóa học"), "đào tạo nhân viên"),
        (("chi phí", "công tác", "tạm ứng"), "quy trình tài chính"),
    )
    for keywords, topic in topics:
        if any(keyword in lowered for keyword in keywords):
            return topic
    return "chính sách nội bộ"


# ─── Full Enrichment Pipeline ────────────────────────────


def enrich_chunks(
    chunks: list[dict],
    methods: list[str] | None = None,
) -> list[EnrichedChunk]:
    """
    Chạy enrichment pipeline trên danh sách chunks. (Đã implement sẵn — dùng functions ở trên)

    Có 2 chế độ:
    - methods cụ thể (["summary"], ["contextual"]...): gọi từng function riêng (tốt cho học/debug)
    - methods=["combined"] hoặc None: 1 API call duy nhất cho tất cả (tốt cho production)

    Args:
        chunks: List of {"text": str, "metadata": dict}
        methods: Default None → combined mode (1 call/chunk).
                 Options: "summary", "hyqa", "contextual", "metadata", "combined"
    """
    if methods is None:
        methods = ["combined"]

    use_combined = "combined" in methods

    enriched = []
    for i, chunk in enumerate(chunks):
        text = chunk["text"]
        source = chunk.get("metadata", {}).get("source", "")

        if use_combined:
            result = _enrich_single_call(text, source)
            summary = result.get("summary", "")
            questions = result.get("questions", [])
            context_line = result.get("context", "")
            enriched_text = f"{context_line}\n\n{text}" if context_line else text
            auto_meta = result.get("metadata", {})
        else:
            summary = summarize_chunk(text) if "summary" in methods else ""
            questions = generate_hypothesis_questions(text) if "hyqa" in methods else []
            enriched_text = contextual_prepend(text, source) if "contextual" in methods else text
            auto_meta = extract_metadata(text) if "metadata" in methods else {}

        enriched.append(EnrichedChunk(
            original_text=text,
            enriched_text=enriched_text,
            summary=summary,
            hypothesis_questions=questions,
            auto_metadata={**chunk.get("metadata", {}), **auto_meta},
            method="+".join(methods),
        ))

        if (i + 1) % 10 == 0 or (i + 1) == len(chunks):
            print(f"  Enriched {i + 1}/{len(chunks)} chunks...", flush=True)

    return enriched


# ─── Main ────────────────────────────────────────────────

if __name__ == "__main__":
    sample = "Nhân viên chính thức được nghỉ phép năm 12 ngày làm việc mỗi năm. Số ngày nghỉ phép tăng thêm 1 ngày cho mỗi 5 năm thâm niên công tác."

    print("=== Enrichment Pipeline Demo ===\n")
    print(f"Original: {sample}\n")

    s = summarize_chunk(sample)
    print(f"Summary: {s}\n")

    qs = generate_hypothesis_questions(sample)
    print(f"HyQA questions: {qs}\n")

    ctx = contextual_prepend(sample, "Sổ tay nhân viên VinUni 2024")
    print(f"Contextual: {ctx}\n")

    meta = extract_metadata(sample)
    print(f"Auto metadata: {meta}")
