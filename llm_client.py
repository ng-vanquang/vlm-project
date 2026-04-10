"""
llm_client.py – Thin wrapper around the NVIDIA NIM API using raw HTTP requests.

Provides two helpers:
  • `call_vlm`  – sends a multimodal (image + text) message to the VLM and
                   parses the JSON response into a Pydantic model.
  • `call_llm`  – sends a plain text message and returns the raw string reply.

When `enable_thinking` is active, Gemma-4 returns content=None and places
its output (including reasoning) in the `reasoning_content` field. This
module handles both cases transparently.
"""

from __future__ import annotations

import json
import logging
import re
import requests
from typing import Optional, Type, TypeVar

from pydantic import BaseModel

from config import NVIDIA_API_KEY, NVIDIA_BASE_URL, VLM_MODEL, LLM_MODEL

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


# ── Response extraction helper ────────────────────────────────────────────────

def _extract_raw_content(response_json: dict) -> str:
    """
    Pull the model's text output from the API response, checking both
    `content` and `reasoning_content` fields (Gemma-4 with thinking mode
    puts everything in `reasoning_content` and leaves `content` as None).
    """
    message = (
        response_json
        .get("choices", [{}])[0]
        .get("message", {})
    )

    # Primary: standard content field
    content = message.get("content")
    if content is not None:
        return content.strip()

    # Fallback: reasoning_content (Gemma-4 thinking mode)
    reasoning = message.get("reasoning_content")
    if reasoning is not None:
        return reasoning.strip()

    # Last resort: reasoning field
    reasoning2 = message.get("reasoning")
    if reasoning2 is not None:
        return reasoning2.strip()

    raise ValueError(
        "API response contained no usable content. "
        f"Message keys: {list(message.keys())}"
    )


def _extract_json_from_text(text: str) -> str:
    """
    Extract a JSON object from text that might contain thinking/reasoning
    before or after the actual JSON block.

    Handles:
      1. Pure JSON string
      2. JSON wrapped in ```json ... ``` fences
      3. JSON object embedded in free-text (brace-counting extraction)
    """
    text = text.strip()

    # 1) Strip markdown fences
    if "```" in text:
        # Find content within ```json ... ``` or ``` ... ```
        fence_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?\s*```', text, re.DOTALL)
        if fence_match:
            text = fence_match.group(1).strip()

    # 2) If it already looks like clean JSON, return it
    if text.startswith("{"):
        return text

    # 3) Find all JSON blocks using brace-counting (supports nested objects)
    json_blocks = []
    i = 0
    while i < len(text):
        if text[i] == '{':
            depth = 0
            start = i
            in_string = False
            escape_next = False
            while i < len(text):
                ch = text[i]
                if escape_next:
                    escape_next = False
                elif ch == '\\' and in_string:
                    escape_next = True
                elif ch == '"' and not escape_next:
                    in_string = not in_string
                elif not in_string:
                    if ch == '{':
                        depth += 1
                    elif ch == '}':
                        depth -= 1
                        if depth == 0:
                            json_blocks.append(text[start:i+1])
                            break
                i += 1
        i += 1

    if json_blocks:
        # Try each block from last to first (final answer usually at the end)
        for block in reversed(json_blocks):
            try:
                json.loads(block)  # validate it's actually valid JSON
                return block
            except json.JSONDecodeError:
                continue
        # If none parse cleanly, return the last one anyway
        return json_blocks[-1]

    # 4) Nothing found — return the original text and let the caller fail
    #    with a clear Pydantic validation error
    return text


# ── Multimodal (VLM) call ─────────────────────────────────────────────────────

def call_vlm(
    system_prompt: str,
    user_text: str,
    image_b64: str,
    response_model: Type[T],
    model: str = VLM_MODEL,
    temperature: float = 0.1,
    max_tokens: int = 2048,
) -> T:
    """
    Send a multimodal prompt (text + base-64 image) to the VLM and parse the
    JSON response into *response_model*.
    """
    schema_json = json.dumps(response_model.model_json_schema(), indent=2)

    enhanced_system = (
        f"{system_prompt}\n\n"
        "Your response MUST be a valid JSON object that strictly conforms to "
        "the following JSON Schema. Do NOT wrap it in markdown code fences or "
        "add any other text outside the JSON object.\n\n"
        f"Schema:\n{schema_json}"
    )

    messages = [
        {"role": "system", "content": enhanced_system},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_text},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{image_b64}"
                    }
                }
            ]
        }
    ]

    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
        "chat_template_kwargs": {"enable_thinking": True},
    }

    headers = {
        "Authorization": f"Bearer {NVIDIA_API_KEY}",
        "Accept": "application/json",
    }

    url = f"{NVIDIA_BASE_URL.rstrip('/')}/chat/completions"

    logger.debug("Calling VLM model=%s", model)
    response = requests.post(url, headers=headers, json=payload)

    if response.status_code != 200:
        logger.error("API Error: %d - %s", response.status_code, response.text[:500])
        response.raise_for_status()

    resp_json = response.json()
    raw = _extract_raw_content(resp_json)
    logger.debug("VLM raw (first 300 chars): %s", raw[:300])

    # Extract the JSON portion from potentially mixed thinking + answer text
    json_str = _extract_json_from_text(raw)
    logger.debug("VLM extracted JSON (first 300 chars): %s", json_str[:300])

    parsed = response_model.model_validate_json(json_str)
    return parsed


# ── Text-only (LLM) call ──────────────────────────────────────────────────────

def call_llm(
    system_prompt: str,
    user_text: str,
    model: str = LLM_MODEL,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    response_model: Optional[Type[T]] = None,
) -> str | T:
    """
    Send a plain-text prompt to the LLM.

    If *response_model* is provided, expects JSON output and parses it.
    Otherwise returns the raw string content.
    """
    if response_model is not None:
        schema_json = json.dumps(response_model.model_json_schema(), indent=2)
        system_prompt = (
            f"{system_prompt}\n\n"
            "Respond ONLY with a valid JSON object matching this schema "
            "(no markdown, no extra text):\n\n"
            f"{schema_json}"
        )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_text},
    ]

    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
        "chat_template_kwargs": {"enable_thinking": True},
    }

    headers = {
        "Authorization": f"Bearer {NVIDIA_API_KEY}",
        "Accept": "application/json",
    }

    url = f"{NVIDIA_BASE_URL.rstrip('/')}/chat/completions"

    logger.debug("Calling LLM model=%s", model)
    response = requests.post(url, headers=headers, json=payload)

    if response.status_code != 200:
        logger.error("API Error: %d - %s", response.status_code, response.text[:500])
        response.raise_for_status()

    resp_json = response.json()
    raw = _extract_raw_content(resp_json)
    logger.debug("LLM raw (first 300 chars): %s", raw[:300])

    if response_model is not None:
        json_str = _extract_json_from_text(raw)
        logger.debug("LLM extracted JSON (first 300 chars): %s", json_str[:300])
        return response_model.model_validate_json(json_str)

    return raw
