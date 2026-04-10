"""
main.py – CLI entry point for the Multi-Agent Document QA system.

Usage
─────
  python main.py --image path/to/document.jpg
  python main.py --image path/to/document.jpg --question "What is the total amount?"
  python main.py --image path/to/document.jpg --question "..." --output result.json

The script:
  1. Builds the LangGraph multi-agent pipeline.
  2. Runs the pipeline on the supplied image.
  3. Optionally builds a vector store from extracted raw text (for richer QA).
  4. Prints / saves the final answer with image citations.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import io
from pathlib import Path
from typing import Optional

# ── Fix Windows encoding ──────────────────────────────────────────────────────
# Windows terminals often default to cp1252 which cannot print Unicode symbols.
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

from graph import build_graph
from schemas import GraphState, QAAnswer
from vector_store import build_from_extraction


def _setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s  %(levelname)-8s  %(name)s – %(message)s",
        datefmt="%H:%M:%S",
    )


def _print_banner() -> None:
    print("\n" + "=" * 60)
    print("  Multi-Agent Document QA  |  Powered by NVIDIA NIM + LangGraph")
    print("=" * 60 + "\n")


def run_pipeline(
    image_path: str,
    question: Optional[str] = None,
    output_path: Optional[str] = None,
) -> dict:
    """
    Run the full multi-agent pipeline.

    Parameters
    ----------
    image_path  : Absolute or relative path to the document image.
    question    : (Optional) Natural-language question to answer.
    output_path : (Optional) JSON file path to write results to.

    Returns
    -------
    The final graph state dict containing all intermediate and final results.
    """
    logger = logging.getLogger(__name__)

    # ── Build the graph ───────────────────────────────────────────────────────
    app = build_graph()

    # ── Initial state ─────────────────────────────────────────────────────────
    initial_state: dict = {
        "image_path":    str(Path(image_path).resolve()),
        "user_question": question,
        # All other fields default to None / 0 (see GraphState definition)
        "image_b64":        None,
        "document_type":    None,
        "extraction_result": None,
        "audit_result":     None,
        "audit_retries":    0,
        "qa_answer":        None,
        "error":            None,
        "vector_store":     None,
    }

    # ── Run the pipeline ──────────────────────────────────────────────────────
    logger.info("Starting pipeline for: %s", image_path)
    final_state: dict = app.invoke(initial_state)

    # ── Build vector store from extracted text (post-pipeline enrichment) ─────
    extraction = final_state.get("extraction_result")
    if extraction and extraction.get("raw_text"):
        logger.info("Building vector store from raw OCR text …")
        # extraction is a dict (LangGraph serialises Pydantic to dict)
        vs = build_from_extraction(extraction["raw_text"])
        if vs is not None:
            final_state["vector_store"] = vs
            logger.info("Vector store ready.")

    # ── Pretty-print results ──────────────────────────────────────────────────
    _display_results(final_state)

    # ── Optionally save to JSON ───────────────────────────────────────────────
    if output_path:
        _save_results(final_state, output_path)

    return final_state


def _display_results(state: dict) -> None:
    """Print a human-readable summary of the pipeline outcome."""
    print("\n" + "─" * 60)

    error = state.get("error")
    if error:
        print(f"  ✗  Pipeline error: {error}")
        return

    # Document type
    doc_type = state.get("document_type")
    print(f"  📄  Document type : {doc_type}")

    # Extraction summary
    extraction = state.get("extraction_result")
    if extraction:
        fields = extraction.get("fields", [])
        print(f"  🔍  Fields found  : {len(fields)}")
        for f in fields[:10]:                 # show first 10 fields
            key  = f.get("key",   "?")
            val  = f.get("value", "?")
            conf = f.get("confidence", 0.0)
            print(f"      • {key:<30} {val:<30}  (conf={conf:.2f})")
        if len(fields) > 10:
            print(f"      … and {len(fields) - 10} more fields.")

    # Audit
    audit = state.get("audit_result")
    if audit:
        status = audit.get("status", "?")
        conf   = audit.get("overall_confidence", 0.0)
        n_conf = len(audit.get("conflicts", []))
        print(f"\n  ✅  Audit status  : {status}  (confidence={conf:.2f}, conflicts={n_conf})")

    # QA Answer
    qa = state.get("qa_answer")
    if qa:
        print(f"\n  💬  Question      : {qa.get('question', '')}")
        print(f"  💡  Answer        : {qa.get('answer', '')}")
        citations = qa.get("citations", [])
        if citations:
            print(f"\n  📌  Citations ({len(citations)}):")
            for c in citations:
                bbox = c.get("bbox")
                bbox_str = str(bbox) if bbox else "n/a"
                print(f"      • [{c.get('field_key')}] = {c.get('value')}  bbox:{bbox_str}")

    print("─" * 60 + "\n")


def _save_results(state: dict, output_path: str) -> None:
    """Serialise the final state to a JSON file (excluding non-serialisable objects)."""
    logger = logging.getLogger(__name__)
    # Remove non-JSON-serialisable fields
    safe_state = {
        k: v for k, v in state.items()
        if k not in ("image_b64", "vector_store")
    }

    # Convert Pydantic models to dicts if still present
    for key in ("extraction_result", "audit_result", "qa_answer"):
        val = safe_state.get(key)
        if hasattr(val, "model_dump"):
            safe_state[key] = val.model_dump()

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(safe_state, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Results saved to: %s", output_path)
    print(f"  💾  Results saved to: {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-Agent Document QA – extract and query any scanned document.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --image invoice.png
  python main.py --image contract.jpg --question "When does the contract expire?"
  python main.py --image receipt.png  --question "What is the total?" --output result.json
        """,
    )
    parser.add_argument(
        "--image", "-i", required=True,
        help="Path to the document image (PNG, JPG, TIFF, …).",
    )
    parser.add_argument(
        "--question", "-q", default=None,
        help="Natural-language question to answer from the document.",
    )
    parser.add_argument(
        "--output", "-o", default=None,
        help="Path to save the JSON result (optional).",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    _setup_logging(args.log_level)
    _print_banner()

    try:
        run_pipeline(
            image_path=args.image,
            question=args.question,
            output_path=args.output,
        )
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        sys.exit(0)
    except Exception as exc:
        logging.getLogger(__name__).exception("Unhandled error: %s", exc)
        sys.exit(1)
