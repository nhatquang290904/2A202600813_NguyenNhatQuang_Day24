from __future__ import annotations

"""
Module 1: Advanced Chunking Strategies
=======================================
Implement semantic, hierarchical, và structure-aware chunking.
So sánh với basic chunking (baseline) để thấy improvement.

Test: pytest tests/test_m1.py
"""

import glob
import os
import re
import sys
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (DATA_DIR, HIERARCHICAL_PARENT_SIZE, HIERARCHICAL_CHILD_SIZE,
                    SEMANTIC_THRESHOLD)


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)
    parent_id: str | None = None


def _extract_pdf_text(path: str) -> str:
    """Extract text layer từ PDF. Trả về "" nếu PDF là scan ảnh (không có text)."""
    try:
        from pypdf import PdfReader
    except ImportError:
        print("  pypdf is not installed; skipping PDF files.")
        return ""

    reader = PdfReader(path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages).strip()


def load_documents(data_dir: str = DATA_DIR) -> list[dict]:
    """Load tất cả markdown và PDF (có text layer) từ data/. (Đã implement sẵn)

    - .md: đọc trực tiếp.
    - .pdf: trích text layer bằng pypdf. PDF scan ảnh (không có text) bị bỏ qua
      kèm cảnh báo — RAG text-based không xử lý được scan nếu chưa OCR.
    """
    docs = []
    for fp in sorted(glob.glob(os.path.join(data_dir, "*.md"))):
        with open(fp, encoding="utf-8") as f:
            docs.append({"text": f.read(), "metadata": {"source": os.path.basename(fp)}})

    for fp in sorted(glob.glob(os.path.join(data_dir, "*.pdf"))):
        text = _extract_pdf_text(fp)
        if text:
            docs.append({"text": text, "metadata": {"source": os.path.basename(fp)}})
        else:
            print(f"  ⚠️  Bỏ qua {os.path.basename(fp)}: PDF scan ảnh, không có text layer (cần OCR).")

    return docs


# ─── Baseline: Basic Chunking (để so sánh) ──────────────


def chunk_basic(text: str, chunk_size: int = 500, metadata: dict | None = None) -> list[Chunk]:
    """
    Basic chunking: split theo paragraph (\\n\\n).
    Đây là baseline — KHÔNG phải mục tiêu của module này.
    (Đã implement sẵn)
    """
    metadata = metadata or {}
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current = ""
    for i, para in enumerate(paragraphs):
        if len(current) + len(para) > chunk_size and current:
            chunks.append(Chunk(text=current.strip(), metadata={**metadata, "chunk_index": len(chunks)}))
            current = ""
        current += para + "\n\n"
    if current.strip():
        chunks.append(Chunk(text=current.strip(), metadata={**metadata, "chunk_index": len(chunks)}))
    return chunks


# ─── Strategy 1: Semantic Chunking ───────────────────────


def chunk_semantic(text: str, threshold: float = SEMANTIC_THRESHOLD,
                   metadata: dict | None = None) -> list[Chunk]:
    """
    Split text by sentence similarity — nhóm câu cùng chủ đề.
    Tốt hơn basic vì không cắt giữa ý.
    """
    metadata = dict(metadata or {})
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+|\n{2,}", text.strip())
        if sentence.strip()
    ]
    if not sentences:
        return []

    try:
        import numpy as np
        from sentence_transformers import SentenceTransformer

        allow_downloads = os.getenv("RAG_ALLOW_MODEL_DOWNLOADS", "").lower() in {
            "1", "true", "yes",
        }
        model = SentenceTransformer(
            "all-MiniLM-L6-v2",
            local_files_only=not allow_downloads,
        )
        embeddings = np.asarray(model.encode(sentences, show_progress_bar=False))

        groups: list[list[str]] = [[sentences[0]]]
        for index in range(1, len(sentences)):
            left, right = embeddings[index - 1], embeddings[index]
            similarity = float(
                np.dot(left, right)
                / (np.linalg.norm(left) * np.linalg.norm(right) + 1e-9)
            )
            if similarity < threshold:
                groups.append([sentences[index]])
            else:
                groups[-1].append(sentences[index])

        return [
            Chunk(
                text=" ".join(group),
                metadata={**metadata, "strategy": "semantic", "chunk_index": index},
            )
            for index, group in enumerate(groups)
        ]
    except Exception as exc:
        print(f"  Semantic model unavailable; using basic fallback: {exc}")
        fallback = chunk_basic(text, metadata=metadata)
        for index, chunk in enumerate(fallback):
            chunk.metadata.update(strategy="semantic", chunk_index=index, fallback="basic")
        return fallback


# ─── Strategy 2: Hierarchical Chunking ──────────────────


def chunk_hierarchical(text: str, parent_size: int = HIERARCHICAL_PARENT_SIZE,
                       child_size: int = HIERARCHICAL_CHILD_SIZE,
                       metadata: dict | None = None) -> tuple[list[Chunk], list[Chunk]]:
    """
    Parent-child hierarchy: retrieve child (precision) → return parent (context).
    Đây là default recommendation cho production RAG.

    Returns:
        (parents, children) — mỗi child có parent_id link đến parent.
    """
    if parent_size <= 0 or child_size <= 0:
        raise ValueError("parent_size and child_size must be positive")

    metadata = dict(metadata or {})
    paragraphs = [part.strip() for part in re.split(r"\n{2,}", text) if part.strip()]
    parent_texts = _pack_text_units(paragraphs, parent_size)
    parents: list[Chunk] = []
    children: list[Chunk] = []

    source = re.sub(r"[^\w-]+", "_", str(metadata.get("source", "document"))).strip("_")
    for parent_index, parent_text in enumerate(parent_texts):
        parent_id = f"{source or 'document'}_parent_{parent_index}"
        parent = Chunk(
            text=parent_text,
            metadata={
                **metadata,
                "strategy": "hierarchical",
                "chunk_type": "parent",
                "chunk_index": parent_index,
                "parent_id": parent_id,
            },
            parent_id=parent_id,
        )
        parents.append(parent)

        child_units = [
            unit.strip()
            for unit in re.split(r"(?<=[.!?])\s+|\n+", parent_text)
            if unit.strip()
        ]
        for child_index, child_text in enumerate(_pack_text_units(child_units, child_size)):
            children.append(Chunk(
                text=child_text,
                metadata={
                    **metadata,
                    "strategy": "hierarchical",
                    "chunk_type": "child",
                    "chunk_index": child_index,
                    "parent_id": parent_id,
                },
                parent_id=parent_id,
            ))

    return parents, children


# ─── Strategy 3: Structure-Aware Chunking ────────────────


def chunk_structure_aware(text: str, metadata: dict | None = None) -> list[Chunk]:
    """
    Parse markdown headers → chunk theo logical structure.
    Giữ nguyên tables, code blocks, lists — không cắt giữa chừng.
    """
    metadata = dict(metadata or {})
    header_pattern = re.compile(r"^#{1,6}\s+.+$", flags=re.MULTILINE)
    matches = list(header_pattern.finditer(text))
    chunks: list[Chunk] = []

    def add_chunk(chunk_text: str, section: str) -> None:
        chunk_text = chunk_text.strip()
        if not chunk_text:
            return
        chunks.append(Chunk(
            text=chunk_text,
            metadata={
                **metadata,
                "strategy": "structure",
                "section": section,
                "chunk_index": len(chunks),
            },
        ))

    if not matches:
        add_chunk(text, metadata.get("source", "document"))
        return chunks

    add_chunk(text[:matches[0].start()], "preamble")
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        header = match.group(0).strip()
        add_chunk(text[match.start():end], header.lstrip("# ").strip())
    return chunks


def _pack_text_units(units: list[str], max_size: int) -> list[str]:
    """Pack logical units without dropping text; split oversized units on whitespace."""
    expanded: list[str] = []
    for unit in units:
        remaining = unit.strip()
        while len(remaining) > max_size:
            split_at = remaining.rfind(" ", 0, max_size + 1)
            if split_at <= 0:
                split_at = max_size
            expanded.append(remaining[:split_at].strip())
            remaining = remaining[split_at:].strip()
        if remaining:
            expanded.append(remaining)

    packed: list[str] = []
    current = ""
    for unit in expanded:
        candidate = f"{current}\n\n{unit}" if current else unit
        if current and len(candidate) > max_size:
            packed.append(current)
            current = unit
        else:
            current = candidate
    if current:
        packed.append(current)
    return packed


# ─── A/B Test: Compare All Strategies ────────────────────


def compare_strategies(documents: list[dict]) -> dict:
    """
    Run all strategies on documents and compare.
    (Đã implement sẵn — sẽ hoạt động khi bạn implement 3 strategies ở trên)
    """
    def _stats(chunk_list):
        lengths = [len(c.text) for c in chunk_list]
        if not lengths:
            return {"count": 0, "avg_len": 0, "min_len": 0, "max_len": 0}
        return {
            "count": len(lengths),
            "avg_len": round(sum(lengths) / len(lengths)),
            "min_len": min(lengths),
            "max_len": max(lengths),
        }

    all_text = "\n\n".join(d["text"] for d in documents)
    meta = {"source": "all"}

    basic = chunk_basic(all_text, metadata=meta)
    semantic = chunk_semantic(all_text, metadata=meta)
    parents, children = chunk_hierarchical(all_text, metadata=meta)
    structure = chunk_structure_aware(all_text, metadata=meta)

    results = {
        "basic": _stats(basic),
        "semantic": _stats(semantic),
        "hierarchical": {**_stats(children), "parents": len(parents)},
        "structure": _stats(structure),
    }

    print(f"{'Strategy':<15} {'Chunks':>7} {'Avg':>5} {'Min':>5} {'Max':>5}")
    for name, s in results.items():
        print(f"{name:<15} {s['count']:>7} {s['avg_len']:>5} {s['min_len']:>5} {s['max_len']:>5}")

    return results


if __name__ == "__main__":
    docs = load_documents()
    print(f"Loaded {len(docs)} documents")
    results = compare_strategies(docs)
    for name, stats in results.items():
        print(f"  {name}: {stats}")
