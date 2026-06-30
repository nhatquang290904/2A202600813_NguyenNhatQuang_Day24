"""Shared configuration for Lab 24: Eval + Guardrail Stack."""

import os
from dotenv import load_dotenv

load_dotenv()

# --- API Keys ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
HF_TOKEN = os.getenv("HF_TOKEN", "")  # Optional: for HuggingFace models

# --- LLM config (consumed by the copied Day 18 modules: m4_eval, m5_enrichment,
#     pipeline). Mirrors Day 18's config so evaluate_ragas() and friends import
#     cleanly here. OFFLINE_MODE forces the built-in offline fallbacks. ---
OFFLINE_MODE = os.getenv("OFFLINE_MODE", "").strip().lower() in {"1", "true", "yes", "on"}
LLM_PROVIDER = "openrouter" if OPENROUTER_API_KEY else "openai"
LLM_API_KEY = "" if OFFLINE_MODE else (OPENROUTER_API_KEY or OPENAI_API_KEY)
LLM_BASE_URL = os.getenv(
    "LLM_BASE_URL",
    "https://openrouter.ai/api/v1" if OPENROUTER_API_KEY else "",
)
LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "openai/gpt-4o-mini" if OPENROUTER_API_KEY else "gpt-4o-mini",
)
GENERATION_MAX_TOKENS = int(os.getenv("GENERATION_MAX_TOKENS", "256"))
RAGAS_MAX_TOKENS = int(os.getenv("RAGAS_MAX_TOKENS", "512"))
RAGAS_EMBEDDING_MODEL = os.getenv("RAGAS_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
OPENROUTER_SITE_URL = os.getenv("OPENROUTER_SITE_URL", "")
OPENROUTER_APP_NAME = os.getenv("OPENROUTER_APP_NAME", "Lab24 Eval+Guard")


def create_llm_client():
    """Create an OpenAI SDK client for either OpenRouter or OpenAI."""
    if not LLM_API_KEY:
        return None
    from openai import OpenAI

    kwargs = {"api_key": LLM_API_KEY}
    if LLM_BASE_URL:
        kwargs["base_url"] = LLM_BASE_URL
    if LLM_PROVIDER == "openrouter":
        headers = {"X-Title": OPENROUTER_APP_NAME}
        if OPENROUTER_SITE_URL:
            headers["HTTP-Referer"] = OPENROUTER_SITE_URL
        kwargs["default_headers"] = headers
    return OpenAI(**kwargs)

# --- Qdrant (same as Day 18) ---
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
COLLECTION_NAME = "lab24_production"

# --- Embedding (same as Day 18) ---
EMBEDDING_MODEL = "BAAI/bge-m3"
EMBEDDING_DIM = 1024

# --- Chunking (same as Day 18) ---
HIERARCHICAL_PARENT_SIZE = 2048
HIERARCHICAL_CHILD_SIZE = 256
SEMANTIC_THRESHOLD = 0.85

# --- Search (same as Day 18) ---
BM25_TOP_K = 20
DENSE_TOP_K = 20
HYBRID_TOP_K = 20
RERANK_TOP_K = 3

# --- Paths ---
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
TEST_SET_PATH = os.path.join(os.path.dirname(__file__), "test_set_50q.json")
ANSWERS_PATH = os.path.join(os.path.dirname(__file__), "answers_50q.json")
HUMAN_LABELS_PATH = os.path.join(os.path.dirname(__file__), "human_labels_10q.json")
ADVERSARIAL_SET_PATH = os.path.join(os.path.dirname(__file__), "adversarial_set_20.json")
GUARDRAILS_CONFIG_DIR = os.path.join(os.path.dirname(__file__), "guardrails")

# --- LLM Judge ---
# Provider-agnostic: defaults to gpt-4o-mini, but can be overridden via env so the
# same code runs against Groq (OpenAI-compatible), e.g. JUDGE_MODEL=llama-3.3-70b-versatile.
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gpt-4o-mini")

# --- Guardrail latency budget ---
LATENCY_BUDGET_P95_MS = 500  # target: full guard stack P95 < 500ms
PRESIDIO_LANGUAGE = "en"    # Presidio base language; custom VN recognizers added via PatternRecognizer
