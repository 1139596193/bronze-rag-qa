"""Shared DeepSeek OpenAI-compatible client with retry and usage tracking."""

import os
import time
from typing import Any, Dict, List, Tuple

from dotenv import load_dotenv
from openai import OpenAI


def get_deepseek_client(base_url: str = "https://api.deepseek.com") -> OpenAI:
    load_dotenv()
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is missing in environment or .env")
    # Accept-Encoding: identity avoids httpx2 decoder bug on Windows conda env
    return OpenAI(
        api_key=api_key,
        base_url=base_url,
        default_headers={"Accept-Encoding": "identity"},
    )


def call_chat(
    client: OpenAI,
    messages: List[Dict[str, str]],
    model: str = "deepseek-chat",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    max_retries: int = 4,
) -> Tuple[str, Dict[str, Any]]:
    last_err: Exception | None = None
    for attempt in range(max_retries):
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
            )
            latency = time.perf_counter() - t0
            text = (resp.choices[0].message.content or "").strip()
            usage = resp.usage
            meta = {
                "latency_sec": round(latency, 4),
                "prompt_tokens": getattr(usage, "prompt_tokens", 0) if usage else 0,
                "completion_tokens": getattr(usage, "completion_tokens", 0) if usage else 0,
                "total_tokens": getattr(usage, "total_tokens", 0) if usage else 0,
            }
            return text, meta
        except Exception as exc:
            last_err = exc
            wait_s = min(16, 2 ** attempt)
            print(f"[DeepSeek retry {attempt + 1}/{max_retries}] {exc}; sleeping {wait_s}s...")
            time.sleep(wait_s)
    raise RuntimeError(f"DeepSeek API failed after {max_retries} retries: {last_err}")
