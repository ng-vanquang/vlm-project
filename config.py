"""
config.py – Central configuration for the Multi-Agent Document QA system.
All tuneable knobs live here so nothing is hardcoded inside agent logic.
"""

import os

# ── NVIDIA NIM / LangChain OpenAI-compatible endpoint ────────────────────────
NVIDIA_API_KEY: str = os.getenv(
    "NVIDIA_API_KEY",
    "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",
)
NVIDIA_BASE_URL: str = "https://integrate.api.nvidia.com/v1"

# Vision Language Model used by the Extractor and Auditor agents
VLM_MODEL: str = "google/gemma-4-31b-it"   # strong multimodal model on NIM

# Text-only model used by the Router and QA agents (cheaper / faster)
LLM_MODEL: str = "google/gemma-4-31b-it"

# ── Image pre-processing ──────────────────────────────────────────────────────
PREPROCESS_DESKEW: bool = True
PREPROCESS_DENOISE: bool = True

# ── Orchestration limits ──────────────────────────────────────────────────────
MAX_AUDIT_RETRIES: int = 3          # how many times the Auditor may request re-extraction
AUDIT_CONFIDENCE_THRESHOLD: float = 0.75  # minimum confidence for Auditor to approve

# ── Vector Store (FAISS, in-memory) ──────────────────────────────────────────
EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
VECTOR_STORE_TOP_K: int = 5

# ── Misc ──────────────────────────────────────────────────────────────────────
LOG_LEVEL: str = "INFO"
