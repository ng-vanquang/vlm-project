# 📄 Multi-Agent Document QA

> An automated pipeline for extracting structured information and answering natural-language questions from scanned / image documents — powered by **NVIDIA NIM VLMs** and orchestrated with **LangGraph**.

---

## 🎯 Overview

This system implements a **Stateful Multi-Agent Graph** that processes document images end-to-end:

1. **Ingest** a scanned document (PNG, JPG, TIFF, PDF page, …)
2. **Extract** all key-value fields using a Vision Language Model (VLM)
3. **Audit** the extraction by cross-checking it against the original image (hallucination detection)
4. **Re-extract** if conflicts are found, zooming into the suspected region (Verification Loop)
5. **Answer** a user's natural-language question with citations pointing back to regions on the image

---

## 🏗️ Architecture

### Agent Graph

```
START
  │
  ▼
┌─────────────────────────────────┐
│  Ingestion Node                 │  • Load image from disk
│  vision_utils.py                │  • De-skew (Hough lines)
│                                 │  • Denoise (NL-Means)
│                                 │  • Encode to base-64
└────────────────┬────────────────┘
                 │  error → END
                 ▼
┌─────────────────────────────────┐
│  Router Agent                   │  • Classify document type
│  agents.py                      │    (invoice, receipt, id_card,
│                                 │     contract, medical_report,
│                                 │     bank_statement, unknown)
└────────────────┬────────────────┘
                 ▼
┌─────────────────────────────────┐   ◄──────────────────────────┐
│  Extractor Agent                │   │  Verification Loop        │
│  agents.py                      │   │  (up to 3 retries)        │
│                                 │   │  crop image to            │
│  • Structured VLM prompting     │   │  suspected bbox           │
│  • Per-doc-type field hints     │   │                           │
│  • Returns ExtractionResult     │   │                           │
└────────────────┬────────────────┘   │                           │
                 ▼                    │                           │
┌─────────────────────────────────┐   │                           │
│  Auditor Agent  ★               │   │                           │
│  agents.py                      │   │                           │
│                                 │   │                           │
│  • Cross-checks every field     │   │                           │
│    against the original image   │   │                           │
│  • Detects hallucinations       │   │                           │
│  • Reports FieldConflict list   │   │                           │
│  • Sets retry_focus_bbox        │───┘                           │
└────────────────┬────────────────┘  needs_retry                  │
                 │  approved                                       │
                 ▼                                                 │
┌─────────────────────────────────┐                               │
│  QA Agent                       │                               │
│  agents.py + vector_store.py    │                               │
│                                 │                               │
│  • Answers user question        │                               │
│  • Queries FAISS vector store   │                               │
│  • Returns answer + citations   │                               │
│    (field key, value, bbox)     │                               │
└────────────────┬────────────────┘                               │
                 ▼
               END
```

### Execution Layers

| Layer | Description |
|---|---|
| **Vision Extraction** | OpenCV deskew + denoise → Pillow crop → base-64 JPEG for VLM payloads |
| **Orchestration** | LangGraph `StateGraph` with conditional edges implementing the Verification Loop |
| **Structured Output** | Every VLM response is parsed and validated against a Pydantic schema |
| **Vector Store** | FAISS flat-L2 index over 200-word overlapping text chunks for semantic QA |

---

## 📁 Module Map

```
Project/
├── config.py          # Central configuration (API keys, model names, thresholds)
├── schemas.py         # Pydantic data contracts shared by all agents
├── vision_utils.py    # Vision Extraction Layer
├── llm_client.py      # NVIDIA NIM API wrapper (call_vlm / call_llm)
├── agents.py          # Five agent node functions
├── vector_store.py    # FAISS semantic search over extracted text
├── graph.py           # LangGraph graph assembly + routing logic
├── main.py            # CLI entry point
└── requirements.txt   # Python dependencies
```

### `schemas.py` — Data Contracts

```
GraphState                          ← Shared state flowing through every node
│
├── ExtractionResult
│    ├── document_type: DocumentType (enum)
│    ├── fields: List[ExtractedField]
│    │    ├── key / value / confidence: float
│    │    └── bbox: BoundingBox (x1, y1, x2, y2 — normalised [0, 1])
│    └── raw_text: str
│
├── AuditResult
│    ├── status: AuditStatus  (approved | needs_retry | failed)
│    ├── overall_confidence: float
│    ├── conflicts: List[FieldConflict]
│    └── retry_focus_bbox: BoundingBox
│
└── QAAnswer
     ├── question / answer / confidence
     └── citations: List[Citation]  → field_key + value + bbox
```

---

## ⚙️ Configuration (`config.py`)

| Parameter | Default | Description |
|---|---|---|
| `NVIDIA_API_KEY` | *(env var)* | NVIDIA NIM API key |
| `VLM_MODEL` | `meta/llama-4-scout-17b-16e-instruct` | Vision model for Extractor & Auditor |
| `LLM_MODEL` | `meta/llama-4-scout-17b-16e-instruct` | Text model for Router & QA |
| `PREPROCESS_DESKEW` | `True` | Enable Hough-line deskew |
| `PREPROCESS_DENOISE` | `True` | Enable NL-Means denoising |
| `MAX_AUDIT_RETRIES` | `3` | Max Verification Loop iterations |
| `AUDIT_CONFIDENCE_THRESHOLD` | `0.75` | Minimum confidence to approve |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformer for vector store |
| `VECTOR_STORE_TOP_K` | `5` | Number of chunks returned per semantic search |

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your NVIDIA API key

```bash
# Windows
set NVIDIA_API_KEY=nvapi-...

# Linux / macOS
export NVIDIA_API_KEY=nvapi-...
```

### 3. Run the pipeline

```bash
# Extraction only
python main.py --image invoice.png

# Extraction + natural-language Q&A
python main.py --image contract.jpg --question "When does the contract expire?"

# Save full results to JSON
python main.py --image receipt.png --question "What is the total?" --output result.json

# Verbose debug output
python main.py --image document.jpg --log-level DEBUG
```

### 4. Programmatic usage

```python
from main import run_pipeline

state = run_pipeline(
    image_path="invoice.png",
    question="What is the grand total?",
    output_path="result.json",
)

answer = state["qa_answer"]
print(answer["answer"])          # "The grand total is $1,234.56"
print(answer["citations"])       # [{"field_key": "grand_total", "bbox": {...}}]
```

---

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Agent Orchestration | [LangGraph](https://github.com/langchain-ai/langgraph) |
| Vision Language Model | NVIDIA NIM (OpenAI-compatible endpoint) |
| Structured Output | [Pydantic v2](https://docs.pydantic.dev/) |
| Image Pre-processing | OpenCV + Pillow |
| Vector Store | FAISS (CPU) |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` |

---

## 📋 Supported Document Types

| Type | Extracted Fields |
|---|---|
| **Invoice** | Invoice №, date, vendor, bill-to, line items, subtotal, tax, total, payment terms |
| **Receipt** | Store, date/time, line items, subtotal, tax, total, payment method |
| **ID Card** | Name, DOB, ID №, nationality, issue/expiry dates, gender, address |
| **Contract** | Parties, effective/expiry dates, governing law, obligations, termination, signatures |
| **Medical Report** | Patient, physician, diagnosis (ICD), medications, follow-up |
| **Bank Statement** | Account holder/number, bank, period, balances, transaction list |
| **Unknown** | All detectable key-value pairs |

---

## 🔄 Verification Loop Detail

```
Extractor  →→→  Auditor
                  │
           ┌──── confidence < 0.75 ────────────────────┐
           │     AND retries < 3                        │
           │                                            ▼
           │                               Crop image to retry_focus_bbox
           │                               Re-run Extractor on cropped region
           │                                            │
           └──────────────────────────────── loop ──────┘
                  │
           confidence ≥ 0.75  →  Approved  →  QA Agent
           max retries hit     →  END (best-effort result)
           status == failed    →  END (error)
```

The Auditor agent visually re-reads each bounding box on the original image and compares it to the extracted value, specifically checking for digit transpositions, character OCR errors, and hallucinated values not present in the image.
