"""
schemas.py – Pydantic models (Structured Output contracts) used across all agents.

Every piece of data that flows between agents is typed here so that:
  1. The VLM is forced to produce JSON that matches the schema.
  2. Downstream agents can rely on typed fields without defensive parsing.
  3. The Auditor can diff expected vs. actual fields deterministically.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ── Document types the Router can classify ───────────────────────────────────

class DocumentType(str, Enum):
    INVOICE        = "invoice"
    RECEIPT        = "receipt"
    ID_CARD        = "id_card"
    CONTRACT       = "contract"
    MEDICAL_REPORT = "medical_report"
    BANK_STATEMENT = "bank_statement"
    UNKNOWN        = "unknown"


# ── Bounding box (normalised 0-1 coordinates) ────────────────────────────────

class BoundingBox(BaseModel):
    """
    Normalised page coordinates.
    x1, y1 = top-left;  x2, y2 = bottom-right.
    All values must be in [0, 1].
    """
    x1: float = Field(..., ge=0.0, le=1.0)
    y1: float = Field(..., ge=0.0, le=1.0)
    x2: float = Field(..., ge=0.0, le=1.0)
    y2: float = Field(..., ge=0.0, le=1.0)


# ── Single extracted field ────────────────────────────────────────────────────

class ExtractedField(BaseModel):
    """One key-value pair extracted from the document."""
    key:        str            = Field(..., description="Semantic field name")
    value:      str            = Field(..., description="Raw string value as it appears in the document")
    confidence: float          = Field(..., ge=0.0, le=1.0, description="Model's confidence in this field")
    bbox:       Optional[BoundingBox] = Field(None, description="Bounding box of the value on the page")


# ── Full extraction result from the VLM ──────────────────────────────────────

class ExtractionResult(BaseModel):
    """Complete structured output from the Extractor Agent."""
    document_type:   DocumentType
    fields:          List[ExtractedField]
    raw_text:        Optional[str]   = Field(None, description="Full OCR text if available")
    extraction_notes: Optional[str] = Field(None, description="Any caveats noted during extraction")


# ── Auditor verdict ───────────────────────────────────────────────────────────

class AuditStatus(str, Enum):
    APPROVED   = "approved"
    NEEDS_RETRY = "needs_retry"
    FAILED     = "failed"


class FieldConflict(BaseModel):
    """An individual conflict detected by the Auditor."""
    field_key:        str
    extracted_value:  str
    expected_value:   str
    suspected_bbox:   Optional[BoundingBox] = None
    reason:           str


class AuditResult(BaseModel):
    """Verdict produced by the Auditor Agent."""
    status:           AuditStatus
    overall_confidence: float         = Field(..., ge=0.0, le=1.0)
    conflicts:        List[FieldConflict] = Field(default_factory=list)
    retry_focus_bbox: Optional[BoundingBox] = None   # area to zoom into on re-extraction
    audit_notes:      Optional[str] = None


# ── QA answer with citation ───────────────────────────────────────────────────

class Citation(BaseModel):
    """A citation pointing to a region on the original image."""
    field_key:  str
    value:      str
    bbox:       Optional[BoundingBox] = None
    page:       int = 1


class QAAnswer(BaseModel):
    """Final answer returned to the user."""
    question:   str
    answer:     str
    citations:  List[Citation] = Field(default_factory=list)
    confidence: float          = Field(..., ge=0.0, le=1.0)


# ── LangGraph shared state ────────────────────────────────────────────────────

class GraphState(BaseModel):
    """
    The single source of truth that flows through every node in the graph.
    LangGraph passes this object into every node function and merges returned updates.
    """
    # ── inputs ──
    image_path:       str                        = ""
    user_question:    Optional[str]              = None

    # ── intermediate ──
    image_b64:        Optional[str]              = None   # base-64 encoded image
    document_type:    Optional[DocumentType]     = None
    extraction_result: Optional[ExtractionResult] = None
    audit_result:     Optional[AuditResult]      = None
    audit_retries:    int                        = 0

    # ── output ──
    qa_answer:        Optional[QAAnswer]         = None
    error:            Optional[str]              = None

    # ── vector store (in-memory; passed as opaque object) ──
    vector_store:     Optional[Any]              = None

    class Config:
        arbitrary_types_allowed = True


# ── TypedDict version for LangGraph StateGraph ────────────────────────────────
# LangGraph requires TypedDict (not Pydantic) to properly merge partial
# state updates returned by each node.

from typing import TypedDict

class GraphStateDict(TypedDict, total=False):
    image_path:        str
    user_question:     Optional[str]
    image_b64:         Optional[str]
    document_type:     Optional[str]
    extraction_result: Optional[dict]
    audit_result:      Optional[dict]
    audit_retries:     int
    qa_answer:         Optional[dict]
    error:             Optional[str]
    vector_store:      Optional[Any]
