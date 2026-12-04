"""Provider abstraction for Groq (primary chat), Gemini (embeddings + fallback chat), and Serper."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

import httpx
import numpy as np

from shared.errors import ExternalServiceError
from shared.secrets import get_param

StreamCallback = Callable[[str], None]

# Published reference prices per 1M tokens (USD) for would-be cost awareness in evals.
# Actual spend on Groq / Gemini free tiers is ₹0.
MODEL_PRICE_PER_1M: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.15, 0.75),
    "openai/gpt-oss-20b": (0.10, 0.50),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3-flash-preview": (0.15, 0.60),
    "gemini-embedding-001": (0.01, 0.0),
}


@dataclass
class LLMResult:
    """Completion output paired with token telemetry and would-be cost."""

    text: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def would_be_cost_usd(self) -> float:
        in_price, out_price = MODEL_PRICE_PER_1M.get(self.model, (0.15, 0.60))
        return round(
            (self.prompt_tokens * in_price + self.completion_tokens * out_price) / 1_000_000,
            6,
        )


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4) if text else 0


class LLMClient:
    """Unified free-tier API client with 1 retry on 429/5xx and chat provider fallback."""

    GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
    GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
    SERPER_URL = "https://google.serper.dev/search"

    def __init__(self, timeout: float = 45.0) -> None:
        self.timeout = timeout

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        fast: bool = False,
        temperature: float = 0.2,
        max_tokens: int = 1200,
        stream_cb: Optional[StreamCallback] = None,
        provider_override: Optional[str] = None,
        response_format_json: bool = False,
    ) -> LLMResult:
        """Execute a chat completion using primary provider with 1 retry and fallback."""
        primary = (provider_override or get_param("llm-primary-provider", default="groq") or "groq").lower()
        order = [primary, "gemini" if primary == "groq" else "groq"]
        if provider_override:
            order = [primary]

        last_exc: Optional[Exception] = None
        for idx, provider in enumerate(order):
            try:
                if provider == "groq":
                    return self._call_groq_with_retry(
                        messages=messages,
                        fast=fast,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        stream_cb=stream_cb,
                        response_format_json=response_format_json,
                    )
                return self._call_gemini_with_retry(
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream_cb=stream_cb,
                    response_format_json=response_format_json,
                )
            except Exception as exc:
                last_exc = exc
                if idx == len(order) - 1:
                    break
        sanitized = str(last_exc)
        if "key=" in sanitized:
            sanitized = sanitized.split("key=")[0] + "key=***"
        raise ExternalServiceError(f"All LLM providers failed: {sanitized}") from last_exc

    def embed_texts(self, texts: list[str], batch_size: int = 64) -> tuple[np.ndarray, str]:
        """Embed texts locally using sentence-transformers (all-MiniLM-L6-v2, 384-dim)."""
        from ingestion.embed import embed_texts_local

        return embed_texts_local(texts, batch_size=batch_size)

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single query string into a 1D float32 vector."""
        matrix, _ = self.embed_texts([text], batch_size=1)
        if matrix.shape[0] == 0:
            raise ExternalServiceError("Empty embedding returned for query")
        return matrix[0]

    def web_search(self, query: str, num: int = 5) -> list[dict[str, str]]:
        """Query Google Serper API and return normalized `{title, url, snippet}` results."""
        api_key = get_param("google-serper-api-key") or get_param("serper-api-key")
        if not api_key:
            raise ExternalServiceError("GOOGLE_SERPER_API_KEY / SERPER_API_KEY is not configured")

        with httpx.Client(timeout=20.0) as client:
            resp = self._post_with_one_retry(
                client,
                self.SERPER_URL,
                json={"q": query, "num": num},
                headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
            )
            data = resp.json()

        results: list[dict[str, str]] = []
        answer_box = data.get("answerBox")
        if isinstance(answer_box, dict) and answer_box.get("snippet"):
            results.append(
                {
                    "title": answer_box.get("title", "Search Answer"),
                    "url": answer_box.get("link", ""),
                    "snippet": answer_box.get("snippet", ""),
                }
            )
        for item in data.get("organic", [])[:num]:
            results.append(
                {
                    "title": item.get("title", ""),
                    "url": item.get("link", ""),
                    "snippet": item.get("snippet", ""),
                }
            )
        return results[:num]

    # ------------------------------------------------------------------
    # Provider internals
    # ------------------------------------------------------------------
    def _call_groq_with_retry(
        self,
        messages: list[dict[str, str]],
        fast: bool,
        temperature: float,
        max_tokens: int,
        stream_cb: Optional[StreamCallback],
        response_format_json: bool,
    ) -> LLMResult:
        api_key = get_param("groq-api-key")
        if not api_key:
            raise ExternalServiceError("GROQ_API_KEY is not configured")

        model = (
            os.environ.get("GROQ_FAST_MODEL", "openai/gpt-oss-20b")
            if fast
            else os.environ.get("GROQ_CHAT_MODEL", "openai/gpt-oss-120b")
        )
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        is_reasoning_model = "gpt-oss" in model or "qwen3" in model
        effective_max_tokens = max(max_tokens, 1024) if is_reasoning_model else max_tokens
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": effective_max_tokens,
            "stream": stream_cb is not None,
        }
        if is_reasoning_model:
            payload["reasoning_effort"] = "low"
        if response_format_json:
            payload["response_format"] = {"type": "json_object"}

        for attempt in range(2):
            try:
                if stream_cb is not None:
                    return self._stream_groq(headers, payload, model, messages, stream_cb)
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(self.GROQ_URL, headers=headers, json=payload)
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                        time.sleep(1.0)
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                text = data["choices"][0]["message"]["content"]
                usage = data.get("usage", {})
                return LLMResult(
                    text=text,
                    provider="groq",
                    model=model,
                    prompt_tokens=int(usage.get("prompt_tokens", 0)),
                    completion_tokens=int(usage.get("completion_tokens", 0)),
                )
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                    time.sleep(1.0)
                    continue
                raise
            except httpx.RequestError:
                if attempt == 0:
                    time.sleep(1.0)
                    continue
                raise
        raise ExternalServiceError("Groq call failed after retry")

    def _stream_groq(
        self,
        headers: dict[str, str],
        payload: dict[str, Any],
        model: str,
        messages: list[dict[str, str]],
        stream_cb: StreamCallback,
    ) -> LLMResult:
        chunks: list[str] = []
        prompt_tokens = sum(_estimate_tokens(m.get("content", "")) for m in messages)
        completion_tokens = 0
        with httpx.Client(timeout=self.timeout) as client:
            with client.stream("POST", self.GROQ_URL, headers=headers, json=payload) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    raw = line[6:].strip()
                    if raw == "[DONE]":
                        break
                    event = json.loads(raw)
                    usage = event.get("x_groq", {}).get("usage") or event.get("usage")
                    if isinstance(usage, dict):
                        prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens))
                        completion_tokens = int(usage.get("completion_tokens", completion_tokens))
                    choices = event.get("choices", [])
                    if not choices:
                        continue
                    delta = choices[0].get("delta", {}).get("content")
                    if delta:
                        chunks.append(delta)
                        stream_cb(delta)

        full_text = "".join(chunks)
        if completion_tokens == 0:
            completion_tokens = _estimate_tokens(full_text)
        return LLMResult(
            text=full_text,
            provider="groq",
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def _call_gemini_with_retry(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        stream_cb: Optional[StreamCallback],
        response_format_json: bool,
    ) -> LLMResult:
        api_key = get_param("gemini-api-key")
        if not api_key:
            raise ExternalServiceError("GEMINI_API_KEY is not configured")

        model = os.environ.get("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
        system_parts = [m["content"] for m in messages if m["role"] == "system"]
        contents = [
            {
                "role": "model" if m["role"] == "assistant" else "user",
                "parts": [{"text": m["content"]}],
            }
            for m in messages
            if m["role"] != "system"
        ]

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        if response_format_json:
            payload["generationConfig"]["responseMimeType"] = "application/json"

        for attempt in range(2):
            try:
                if stream_cb is not None:
                    return self._stream_gemini(api_key, model, payload, messages, stream_cb)
                url = f"{self.GEMINI_BASE}/models/{model}:generateContent?key={api_key}"
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(url, json=payload)
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                        time.sleep(1.0)
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                candidates = data.get("candidates", [])
                parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
                text = "".join(p.get("text", "") for p in parts)
                usage = data.get("usageMetadata", {})
                return LLMResult(
                    text=text,
                    provider="gemini",
                    model=model,
                    prompt_tokens=int(usage.get("promptTokenCount", 0)),
                    completion_tokens=int(usage.get("candidatesTokenCount", 0)),
                )
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                    time.sleep(1.0)
                    continue
                raise
            except httpx.RequestError:
                if attempt == 0:
                    time.sleep(1.0)
                    continue
                raise
        raise ExternalServiceError("Gemini call failed after retry")

    def _stream_gemini(
        self,
        api_key: str,
        model: str,
        payload: dict[str, Any],
        messages: list[dict[str, str]],
        stream_cb: StreamCallback,
    ) -> LLMResult:
        url = f"{self.GEMINI_BASE}/models/{model}:streamGenerateContent?alt=sse&key={api_key}"
        chunks: list[str] = []
        prompt_tokens = sum(_estimate_tokens(m.get("content", "")) for m in messages)
        completion_tokens = 0
        with httpx.Client(timeout=self.timeout) as client:
            with client.stream("POST", url, json=payload) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    raw = line[6:].strip()
                    if not raw:
                        continue
                    event = json.loads(raw)
                    usage = event.get("usageMetadata", {})
                    if usage:
                        prompt_tokens = int(usage.get("promptTokenCount", prompt_tokens))
                        completion_tokens = int(usage.get("candidatesTokenCount", completion_tokens))
                    candidates = event.get("candidates", [])
                    if not candidates:
                        continue
                    parts = candidates[0].get("content", {}).get("parts", [])
                    for part in parts:
                        delta = part.get("text", "")
                        if delta:
                            chunks.append(delta)
                            stream_cb(delta)

        full_text = "".join(chunks)
        if completion_tokens == 0:
            completion_tokens = _estimate_tokens(full_text)
        return LLMResult(
            text=full_text,
            provider="gemini",
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    @staticmethod
    def _post_with_one_retry(
        client: httpx.Client,
        url: str,
        json: dict[str, Any],
        headers: dict[str, str],
    ) -> httpx.Response:
        for attempt in range(2):
            resp = client.post(url, json=json, headers=headers)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                time.sleep(1.0)
                continue
            resp.raise_for_status()
            return resp
        raise ExternalServiceError("HTTP POST failed after retry")
