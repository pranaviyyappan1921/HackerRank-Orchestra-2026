"""Ollama LLM/VLM client with thread-safe token and cost tracking."""

from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx


DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
DEFAULT_TEXT_MODEL = os.environ.get("OLLAMA_TEXT_MODEL", "qwen2.5:7b")
DEFAULT_EVAL_MODEL = os.environ.get("OLLAMA_EVAL_MODEL", "qwen2.5:7b")
DEFAULT_VLM_MODEL = os.environ.get("OLLAMA_VLM_MODEL", "qwen2.5vl:3b")


@dataclass
class ModelUsageStats:
    provider: str = "ollama"
    model: str = ""
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_duration_s: float = 0.0
    errors: int = 0
    cost_usd: float = 0.0  # Local Ollama inference has $0 API cost

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "total_duration_s": round(self.total_duration_s, 3),
            "errors": self.errors,
            "cost_usd": round(self.cost_usd, 6),
        }


class UsageTracker:
    """Thread-safe usage accumulator across agent and evaluator runs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stats: dict[str, ModelUsageStats] = {}
        self.requests_processed: int = 0

    def record(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        duration_s: float,
        error: bool = False,
        provider: str = "ollama",
    ) -> None:
        with self._lock:
            key = f"{provider}:{model}"
            if key not in self._stats:
                self._stats[key] = ModelUsageStats(provider=provider, model=model)
            st = self._stats[key]
            st.calls += 1
            st.prompt_tokens += int(prompt_tokens or 0)
            st.completion_tokens += int(completion_tokens or 0)
            st.total_duration_s += float(duration_s or 0.0)
            if error:
                st.errors += 1

    def increment_requests(self, n: int = 1) -> None:
        with self._lock:
            self.requests_processed += n

    def summary(self) -> dict[str, Any]:
        with self._lock:
            models = [st.to_dict() for st in self._stats.values()]
            tot_calls = sum(m["calls"] for m in models)
            tot_in = sum(m["prompt_tokens"] for m in models)
            tot_out = sum(m["completion_tokens"] for m in models)
            tot_tok = tot_in + tot_out
            tot_cost = sum(m["cost_usd"] for m in models)
            tot_dur = sum(m["total_duration_s"] for m in models)
            reqs = max(self.requests_processed, 1)
            return {
                "requests_processed": self.requests_processed,
                "models": models,
                "totals": {
                    "calls": tot_calls,
                    "prompt_tokens": tot_in,
                    "completion_tokens": tot_out,
                    "total_tokens": tot_tok,
                    "avg_tokens_per_request": round(tot_tok / reqs, 2),
                    "total_cost_usd": round(tot_cost, 6),
                    "avg_cost_per_request_usd": round(tot_cost / reqs, 6),
                    "total_duration_s": round(tot_dur, 2),
                },
            }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.summary(), indent=2), encoding="utf-8")


def _extract_json_block(text: str) -> dict[str, Any]:
    """Robustly parse JSON from model output, stripping markdown/think tags if present."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
        return {"result": parsed}
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if m:
            parsed = json.loads(m.group(0))
            if isinstance(parsed, dict):
                return parsed
        raise


class OllamaClient:
    """HTTP client for local Ollama chat, tool-calling, and multimodal vision APIs."""

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_URL,
        tracker: UsageTracker | None = None,
        timeout_s: float = 180.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.tracker = tracker or UsageTracker()
        self.timeout_s = timeout_s
        self._client = httpx.Client(timeout=timeout_s)

    def close(self) -> None:
        self._client.close()

    def list_models(self) -> list[str]:
        try:
            r = self._client.get(f"{self.base_url}/api/tags", timeout=5.0)
            r.raise_for_status()
            return [m["name"] for m in r.json().get("models", [])]
        except Exception:
            return []

    def chat_json(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
        num_ctx: int = 8192,
        num_predict: int = 1200,
        max_retries: int = 2,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Send a chat request with JSON format enforcement and retry on parse errors."""
        last_err: Exception | None = None
        msgs = list(messages)
        for attempt in range(max_retries + 1):
            t0 = time.time()
            payload = {
                "model": model,
                "stream": False,
                "format": "json",
                "keep_alive": "30m",
                "options": {
                    "temperature": temperature,
                    "num_ctx": num_ctx,
                    "num_predict": num_predict,
                },
                "messages": msgs,
            }
            try:
                resp = self._client.post(f"{self.base_url}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
                dt = time.time() - t0
                p_tok = int(data.get("prompt_eval_count") or 0)
                c_tok = int(data.get("eval_count") or 0)
                self.tracker.record(model, p_tok, c_tok, dt, error=False)
                raw = data.get("message", {}).get("content", "")
                parsed = _extract_json_block(raw)
                usage = {
                    "model": model,
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "duration_s": round(dt, 3),
                }
                return parsed, usage
            except Exception as exc:
                dt = time.time() - t0
                self.tracker.record(model, 0, 0, dt, error=True)
                last_err = exc
                if attempt < max_retries:
                    msgs = msgs + [
                        {
                            "role": "user",
                            "content": f"Your previous output could not be parsed as valid JSON ({exc}). Return ONLY valid JSON matching the requested schema.",
                        }
                    ]
                    time.sleep(0.5)
        raise RuntimeError(f"Ollama chat_json failed after retries: {last_err}")

    def analyze_image(
        self,
        model: str,
        image_paths: list[Path],
        prompt: str,
        temperature: float = 0.15,
        num_ctx: int = 4096,
        keep_alive: str | int = 0,
    ) -> tuple[str, dict[str, Any]]:
        """Run a multimodal vision query against one or more local image files."""
        encoded_images = []
        for p in image_paths:
            encoded_images.append(base64.b64encode(p.read_bytes()).decode("ascii"))
        t0 = time.time()
        payload = {
            "model": model,
            "stream": False,
            "keep_alive": keep_alive,
            "options": {"temperature": temperature, "repeat_penalty": 1.2, "num_ctx": num_ctx, "num_predict": 320},
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": encoded_images,
                }
            ],
        }
        resp = self._client.post(f"{self.base_url}/api/chat", json=payload)
        resp.raise_for_status()
        data = resp.json()
        dt = time.time() - t0
        p_tok = int(data.get("prompt_eval_count") or 0)
        c_tok = int(data.get("eval_count") or 0)
        self.tracker.record(model, p_tok, c_tok, dt, error=False)
        content = data.get("message", {}).get("content", "").strip()
        return content, {
            "model": model,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "duration_s": round(dt, 3),
        }
