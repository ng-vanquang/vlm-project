"""
agents.py – The four specialised agents in the multi-agent graph.

Architecture (as per the Technical Report)
───────────────────────────────────────────
  1. Ingestion Node      → load + pre-process image, encode to base-64
  2. Router Agent        → classify document type, select extraction schema
  3. Extractor Agent     → VLM-powered structured extraction
  4. Auditor Agent       → cross-check extracted data against the image;
                           either APPROVE or request re-extraction with a
                           focused bounding box
  5. QA Agent            → answer a user question using the verified JSON
                           + Vector DB; produce answer with image citations

Each function receives the graph state as a plain dict and returns a partial
dict with the keys it wants to update (standard LangGraph node convention).
"""

from __future__ import annotations

import logging
from typing import Dict, Any

from pydantic import BaseModel

from schemas import (
    AuditResult,
    AuditStatus,
    BoundingBox,
    DocumentType,
    ExtractionResult,
    FieldConflict,
    QAAnswer,
    Citation,
)
from llm_client import call_vlm, call_llm
from vision_utils import encode_image_b64
from config import AUDIT_CONFIDENCE_THRESHOLD, MAX_AUDIT_RETRIES

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  INGESTION NODE
# ─────────────────────────────────────────────────────────────────────────────

def ingestion_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Load the image from disk, apply pre-processing (de-skew + denoise),
    and store its base-64 encoding in the graph state.

    This is a pure I/O node – no LLM call needed.
    """
    image_path = state.get("image_path", "")
    logger.info("[Ingestion] Processing image: %s", image_path)

    try:
        image_b64 = encode_image_b64(image_path, bbox=None)
        logger.info("[Ingestion] Image encoded successfully (%d chars).", len(image_b64))
        return {"image_b64": image_b64, "error": None}
    except Exception as exc:          # noqa: BLE001
        logger.error("[Ingestion] Failed: %s", exc)
        return {"error": str(exc)}


# ─────────────────────────────────────────────────────────────────────────────
# 2.  ROUTER AGENT
# ─────────────────────────────────────────────────────────────────────────────

_ROUTER_SYSTEM = """
You are a Document Classification Agent. Your ONLY job is to look at a
document image and determine what type of document it is.

Choose from: invoice, receipt, id_card, contract, medical_report,
bank_statement, unknown.

Return a JSON object with exactly one key:
  { "document_type": "<one of the types above>" }
"""

_ROUTER_USER = "Please classify the document in the image."


def router_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Classify the document type by asking the VLM.
    The result is stored so the Extractor can adapt its prompt accordingly.
    """
    if state.get("error"):
        return {}   # propagate existing error without doing extra work

    image_b64 = state.get("image_b64", "")
    logger.info("[Router] Classifying document type …")

    class RouterOut(BaseModel):
        document_type: DocumentType

    result: RouterOut = call_vlm(
        system_prompt=_ROUTER_SYSTEM,
        user_text=_ROUTER_USER,
        image_b64=image_b64,
        response_model=RouterOut,
        temperature=0.0,
        max_tokens=1024,   # needs headroom for thinking/reasoning tokens
    )

    logger.info("[Router] Document type: %s", result.document_type)
    return {"document_type": result.document_type.value}   # store as string


# ─────────────────────────────────────────────────────────────────────────────
# 3.  EXTRACTOR AGENT
# ─────────────────────────────────────────────────────────────────────────────

_EXTRACTION_HINTS: Dict[str, str] = {
    "invoice":
        "Extract: invoice_number, date, vendor_name, vendor_address, "
        "bill_to_name, bill_to_address, line_items (description, qty, unit_price, total), "
        "subtotal, tax, grand_total, payment_terms.",

    "receipt":
        "Extract: store_name, store_address, date, time, "
        "line_items (name, qty, price), subtotal, tax, total, payment_method.",

    "id_card":
        "Extract: full_name, date_of_birth, id_number, nationality, "
        "issue_date, expiry_date, gender, address.",

    "contract":
        "Extract: parties (names and roles), effective_date, expiry_date, "
        "governing_law, key_obligations (summary per party), "
        "termination_conditions, signatures.",

    "medical_report":
        "Extract: patient_name, patient_id, date_of_report, "
        "physician_name, diagnosis (ICD codes if present), "
        "prescribed_medications, follow_up_instructions.",

    "bank_statement":
        "Extract: account_holder, account_number, bank_name, "
        "statement_period, opening_balance, closing_balance, "
        "transactions (date, description, debit, credit, balance).",

    "unknown":
        "Extract every key-value pair you can identify in the document.",
}

_EXTRACTOR_SYSTEM = """
You are a Precision Document Extraction Agent.

Your task is to extract all relevant information from the provided document
image as structured JSON. Pay careful attention to:
  - Exact numeric values (do not round or paraphrase)
  - Dates in their original format
  - Proper nouns exactly as they appear
  - Spatial positions: for each extracted value, estimate a normalised
    bounding box [x1, y1, x2, y2] in the range [0, 1] relative to the image.

Important: for each field include a confidence score in [0, 1] reflecting how 
certain you are the value is correct.
"""


def extractor_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Use the VLM to extract all key-value data from the document image.
    If a retry_focus_bbox is present in the audit result, pass a cropped
    version of the image to focus the model on the problematic area.
    """
    if state.get("error"):
        return {}

    doc_type_str = state.get("document_type", "unknown") or "unknown"
    hints = _EXTRACTION_HINTS.get(doc_type_str, _EXTRACTION_HINTS["unknown"])
    image_path = state.get("image_path", "")

    # On a retry, crop the image to the bounding box the Auditor suspected
    focus_bbox = None
    audit_result = state.get("audit_result")
    if audit_result:
        bbox_data = (
            audit_result.get("retry_focus_bbox")
            if isinstance(audit_result, dict)
            else getattr(audit_result, "retry_focus_bbox", None)
        )
        if bbox_data:
            if isinstance(bbox_data, dict):
                focus_bbox = BoundingBox(**bbox_data)
            else:
                focus_bbox = bbox_data
            logger.info(
                "[Extractor] Re-extraction focused on bbox: %s",
                focus_bbox.model_dump() if hasattr(focus_bbox, 'model_dump') else focus_bbox,
            )

    image_b64 = encode_image_b64(image_path, bbox=focus_bbox)

    user_text = (
        f"Document type: {doc_type_str}\n\n"
        f"Fields to extract: {hints}\n\n"
        "Return the complete ExtractionResult JSON."
    )

    retries = state.get("audit_retries", 0)
    logger.info("[Extractor] Extracting fields (attempt %d) …", retries + 1)

    result: ExtractionResult = call_vlm(
        system_prompt=_EXTRACTOR_SYSTEM,
        user_text=user_text,
        image_b64=image_b64,
        response_model=ExtractionResult,
        temperature=0.1,
        max_tokens=4096,   # needs headroom for thinking/reasoning tokens
    )

    logger.info("[Extractor] Extracted %d fields.", len(result.fields))
    # Store as dict for LangGraph serialisation
    return {"extraction_result": result.model_dump()}


# ─────────────────────────────────────────────────────────────────────────────
# 4.  AUDITOR AGENT  (Validator)
# ─────────────────────────────────────────────────────────────────────────────

_AUDITOR_SYSTEM = """
You are a Strict Document Auditor Agent.

You will receive:
  1. The original document image.
  2. A JSON object with extracted fields, each with a value and a bounding box.

Your job is to verify EVERY extracted field by visually checking the
corresponding area of the image. Look for:
  - Transcription errors (wrong digits, swapped characters)
  - Hallucinated values (values not visible anywhere on the page)
  - Missing key fields

For each conflict found, record the field key, what was extracted, what the
image actually shows, the bounding box of the conflict area, and a reason.

Assign an overall_confidence [0, 1] representing how much you trust the
extraction as a whole. If overall_confidence < {threshold}, set status to
"needs_retry" and set retry_focus_bbox to the most problematic area.
If you find critical unresolvable conflicts, set status to "failed".
Otherwise set status to "approved".
"""


def auditor_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Cross-check each extracted field against the original image.
    Returns an AuditResult that determines the next graph edge:
      • approved      → proceed to QA
      • needs_retry   → loop back to Extractor (up to MAX_AUDIT_RETRIES)
      • failed        → terminate with error
    """
    if state.get("error") or state.get("extraction_result") is None:
        return {}

    extraction = state["extraction_result"]
    if isinstance(extraction, dict):
        extraction_json = ExtractionResult(**extraction).model_dump_json(indent=2)
    else:
        extraction_json = extraction.model_dump_json(indent=2)

    threshold_txt = str(AUDIT_CONFIDENCE_THRESHOLD)
    image_b64 = state.get("image_b64", "")

    user_text = (
        f"Here is the extraction result:\n\n{extraction_json}\n\n"
        "Please audit every field against what you see in the image and "
        "return a complete AuditResult JSON."
    )

    retries = state.get("audit_retries", 0)
    logger.info("[Auditor] Auditing extraction (retry=%d) …", retries)

    audit: AuditResult = call_vlm(
        system_prompt=_AUDITOR_SYSTEM.format(threshold=threshold_txt),
        user_text=user_text,
        image_b64=image_b64,      # always use the full original image for auditing
        response_model=AuditResult,
        temperature=0.0,
        max_tokens=4096,   # needs headroom for thinking/reasoning tokens
    )

    logger.info(
        "[Auditor] Status=%s  confidence=%.2f  conflicts=%d",
        audit.status,
        audit.overall_confidence,
        len(audit.conflicts),
    )

    # Store as dict for LangGraph serialisation
    updates: Dict[str, Any] = {"audit_result": audit.model_dump()}

    if audit.status == AuditStatus.NEEDS_RETRY:
        updates["audit_retries"] = retries + 1

    if audit.status == AuditStatus.FAILED:
        updates["error"] = (
            f"Auditor rejected extraction after {retries} retries: "
            + (audit.audit_notes or "too many conflicts")
        )

    return updates


# ─────────────────────────────────────────────────────────────────────────────
# 5.  QA AGENT
# ─────────────────────────────────────────────────────────────────────────────

_QA_SYSTEM = """
You are a Document QA Agent. You have access to a JSON object containing
verified key-value pairs extracted from a document.

When a user asks a question:
  1. Find the most relevant fields from the JSON.
  2. Compose a concise, accurate answer.
  3. For each field you used, include a citation with the field key, value,
     and bounding box (from the extraction JSON) so the user can verify the
     answer by looking at the original document.
  4. Set confidence [0, 1] to reflect how certain you are in the answer.
"""


def qa_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Answer the user's question using the verified extraction JSON.
    Optionally also consults the vector store for semantic search over raw text.
    """
    if state.get("error"):
        return {}

    user_question = state.get("user_question")
    if not user_question:
        logger.info("[QA] No question provided; skipping QA step.")
        return {}

    extraction = state.get("extraction_result")
    if extraction is None:
        return {"error": "Cannot answer: extraction result is missing."}

    if isinstance(extraction, dict):
        extraction_json = ExtractionResult(**extraction).model_dump_json(indent=2)
    else:
        extraction_json = extraction.model_dump_json(indent=2)

    # ── Optional: vector store retrieval for raw text chunks ─────────────────
    context_chunks = ""
    vector_store = state.get("vector_store")
    if vector_store is not None:
        try:
            from vector_store import similarity_search
            chunks = similarity_search(vector_store, user_question)
            if chunks:
                context_chunks = (
                    "\n\nAdditional context from vector search:\n"
                    + "\n---\n".join(chunks)
                )
        except Exception as exc:      # noqa: BLE001
            logger.warning("[QA] Vector search failed: %s", exc)

    user_text = (
        f"Verified extraction JSON:\n{extraction_json}"
        f"{context_chunks}\n\n"
        f"User question: {user_question}\n\n"
        "Return a complete QAAnswer JSON."
    )

    logger.info("[QA] Answering: %s", user_question)

    answer: QAAnswer = call_llm(
        system_prompt=_QA_SYSTEM,
        user_text=user_text,
        response_model=QAAnswer,
        temperature=0.2,
        max_tokens=4096,   # needs headroom for thinking/reasoning tokens
    )

    logger.info("[QA] Answer (confidence=%.2f): %s", answer.confidence, answer.answer[:80])
    # Store as dict for LangGraph serialisation
    return {"qa_answer": answer.model_dump()}
