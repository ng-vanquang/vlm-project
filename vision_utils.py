"""
vision_utils.py – Vision Extraction Layer helpers.

Responsibilities
────────────────
• Load an image from disk.
• Pre-process it: de-skewing and denoising (as specified in the report).
• Encode it to base-64 for multimodal API payloads.
• Optionally crop a sub-region identified by a BoundingBox (used during
  Auditor-triggered re-extraction focused on suspected bounding boxes).
"""

from __future__ import annotations

import base64
import io
import logging
from pathlib import Path
from typing import Optional

import numpy as np

# Pillow is used for all image operations; opencv is used for deskew / denoise.
from PIL import Image

from schemas import BoundingBox
from config import PREPROCESS_DESKEW, PREPROCESS_DENOISE

logger = logging.getLogger(__name__)


# ── Internal helpers ──────────────────────────────────────────────────────────

def _deskew(img_np: np.ndarray) -> np.ndarray:
    """
    Correct skew using Hough line detection via OpenCV.
    Falls back gracefully if OpenCV is unavailable or fails.
    """
    try:
        import cv2

        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        # Invert so text is white on black background
        inverted = cv2.bitwise_not(gray)
        # Dilation to merge text into lines
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 5))
        dilated = cv2.dilate(inverted, kernel, iterations=1)
        # Find all non-zero point coordinates
        coords = np.column_stack(np.where(dilated > 0))
        if len(coords) < 10:
            return img_np
        angle = cv2.minAreaRect(coords)[-1]
        # Correct angle range
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
        logger.debug("Deskew angle detected: %.2f°", angle)
        if abs(angle) < 0.5:          # negligible skew – skip rotation
            return img_np
        (h, w) = img_np.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            img_np, M, (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return rotated
    except Exception as exc:          # noqa: BLE001
        logger.warning("Deskew failed (%s); skipping.", exc)
        return img_np


def _denoise(img_np: np.ndarray) -> np.ndarray:
    """
    Apply Non-Local Means denoising via OpenCV.
    Falls back gracefully if OpenCV is unavailable.
    """
    try:
        import cv2

        denoised = cv2.fastNlMeansDenoisingColored(img_np, None, 10, 10, 7, 21)
        logger.debug("Denoising applied.")
        return denoised
    except Exception as exc:          # noqa: BLE001
        logger.warning("Denoise failed (%s); skipping.", exc)
        return img_np


# ── Public API ────────────────────────────────────────────────────────────────

def load_and_preprocess(image_path: str) -> Image.Image:
    """
    Load an image from *image_path*, apply deskew + denoise as configured,
    and return a Pillow Image in RGB mode.
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    pil_img = Image.open(path).convert("RGB")
    img_np  = np.array(pil_img)

    if PREPROCESS_DESKEW:
        img_np = _deskew(img_np)
    if PREPROCESS_DENOISE:
        img_np = _denoise(img_np)

    return Image.fromarray(img_np)


def encode_image_b64(image_path: str, bbox: Optional[BoundingBox] = None) -> str:
    """
    Load, pre-process, and base-64 encode the image at *image_path*.

    Parameters
    ----------
    image_path : str
        Path to the source image.
    bbox : BoundingBox, optional
        If provided, only the region defined by this box is encoded.
        Coordinates are normalised [0, 1] relative to the full image size.

    Returns
    -------
    str
        A base-64 encoded JPEG string (no data-URL prefix).
    """
    pil_img = load_and_preprocess(image_path)

    if bbox is not None:
        w, h = pil_img.size
        left   = int(bbox.x1 * w)
        upper  = int(bbox.y1 * h)
        right  = int(bbox.x2 * w)
        lower  = int(bbox.y2 * h)
        pil_img = pil_img.crop((left, upper, right, lower))
        logger.debug("Cropped to bbox: (%d,%d,%d,%d)", left, upper, right, lower)

    buffer = io.BytesIO()
    pil_img.save(buffer, format="JPEG", quality=95)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    logger.debug("Image encoded to base64 (%d chars).", len(encoded))
    return encoded
