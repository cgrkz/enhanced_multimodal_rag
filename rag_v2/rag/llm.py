"""Minimal chat client for OpenCode Go (OpenAI-compatible chat completions).

OpenCode Go asks clients to send their own User-Agent and a stable
`x-opencode-session` per conversation. The key is read from the project
`.env` (OPENCODE_API_KEY) on every call, so a rotated key is picked up
without restarting anything.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"
BASE_URL = "https://opencode.ai/inference/go/v1"
DEFAULT_MODEL = os.environ.get("RAG_LLM_MODEL", "deepseek-v4.1-flash")
USER_AGENT = "polaris-rag/0.2"
LOG_PATH = PROJECT_ROOT / "rag_v2" / "runs" / "llm_calls.jsonl"

# One session id per process run, so the provider can route and cache sensibly.
SESSION_ID = os.environ.get("RAG_SESSION_ID", f"polaris-rag-{uuid.uuid4()}")


class LLMError(RuntimeError):
    pass


def _api_key() -> str:
    if ENV_PATH.exists():
        m = re.search(r"^OPENCODE_API_KEY=(.+)$", ENV_PATH.read_text(), re.M)
        if m and m.group(1).strip():
            return m.group(1).strip()
    key = os.environ.get("OPENCODE_API_KEY", "").strip()
    if not key:
        raise LLMError(f"OPENCODE_API_KEY not set (looked in {ENV_PATH})")
    return key


def image_part(img) -> dict:
    """OpenAI-style image content part from a PIL image."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}


def chat(
    messages: list[dict],
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    json_mode: bool = False,
    retries: int = 4,
    tag: str = "",
) -> dict:
    """Send a chat completion. Returns {"text", "usage", "model", "latency_s"}."""
    model = model or DEFAULT_MODEL
    body = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    data = json.dumps(body).encode()
    last_err = None
    for attempt in range(retries):
        req = urllib.request.Request(
            f"{BASE_URL}/chat/completions",
            data=data,
            headers={
                "Authorization": f"Bearer {_api_key()}",
                "Content-Type": "application/json",
                "User-Agent": USER_AGENT,
                "x-opencode-session": SESSION_ID,
            },
        )
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                resp = json.loads(r.read())
            latency = time.time() - t0
            msg = resp["choices"][0]["message"]
            out = {
                "text": msg.get("content") or "",
                "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
                "usage": resp.get("usage", {}),
                "model": resp.get("model", model),
                "latency_s": round(latency, 2),
            }
            _log(tag, model, out)
            return out
        except urllib.error.HTTPError as e:
            detail = e.read()[:400].decode(errors="replace")
            last_err = LLMError(f"HTTP {e.code}: {detail}")
            if e.code in (400, 401, 403, 404):
                raise last_err
        except Exception as e:  # network hiccup, timeout
            last_err = LLMError(str(e))
        time.sleep(2 ** attempt)
    raise last_err


def _log(tag: str, model: str, out: dict) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a") as f:
        f.write(json.dumps({"ts": time.time(), "tag": tag, "model": model,
                            "usage": out["usage"], "latency_s": out["latency_s"]}) + "\n")


if __name__ == "__main__":
    print(chat([{"role": "user", "content": "Reply with exactly: OK"}], max_tokens=20, tag="smoke"))
