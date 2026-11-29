"""HTTP client for the 8B selector served by vLLM on Modal.

OpenAI-compatible /v1/chat/completions (the contract vLLM exposes and the
Modal vLLM deployment template serves). The model file lives on a
modal.Volume; the backend calls this endpoint only — never local weights.

Failure semantics (production rules):
  - 429 / 5xx / transport errors: exponential backoff with jitter,
    max_retries attempts, then ModelUnavailable.
  - The caller (compiler composition root) treats ModelUnavailable as
    "use the deterministic default selection" — the static tier keeps the
    agent running; recall safety net = fetch_hidden_context tool in the
    agent's own toolset.
"""
from __future__ import annotations

import os
import random
import time
from typing import Any

import httpx

from .prompt import FROZEN_SYSTEM_PROMPT, Selection, parse_model_output


class ModelUnavailable(Exception):
    """Raised after retries are exhausted. Caller falls back to the
    deterministic default selection."""


class ModelClient:
    def __init__(self, base_url: str | None = None, api_key: str | None = None,
                 model: str | None = None, timeout_s: float = 2.0,
                 max_retries: int = 3, client: httpx.Client | None = None,
                 affinity_key: str | None = None):
        self.base_url = (base_url or os.environ.get(
            "JIT_MODEL_URL", "")).rstrip("/")
        self.api_key = api_key or os.environ.get("JIT_MODEL_KEY", "")
        self.model = model or os.environ.get("JIT_MODEL_NAME",
                                             "jit-selector-8b")
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        # optional: pin one agent's traffic to one Modal replica so vLLM's
        # prefix cache stays hot for it (Modal's documented routing header
        # for Servers; unset = no header, plain round-robin)
        self.affinity_key = affinity_key or os.environ.get(
            "JIT_MODEL_AFFINITY_KEY", "")
        self.stats = {"calls": 0, "retries": 0, "failures": 0,
                      "latency_ms": []}
        self._client = client

    def _http(self) -> httpx.Client:
        if self._client is not None:
            return self._client
        if not self.base_url:
            raise ModelUnavailable(
                "JIT_MODEL_URL is not configured (Modal vLLM endpoint)")
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.affinity_key:
            headers["Modal-Routing-Affinity-Key"] = self.affinity_key
        return httpx.Client(base_url=self.base_url,
                            timeout=self.timeout_s,
                            headers=headers)

    def select(self, user_prompt: str, catalog_ids: set[str],
               ) -> Selection:
        """One selection call. Returns a validated Selection; raises
        ModelUnavailable only after retries are exhausted."""
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": FROZEN_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.0,
            "max_tokens": 512,
            # Qwen3 hard thinking-off switch (model card; the fine-tune
            # targets pure JSON output). Passed through by vLLM into the
            # chat template; unknown to non-Qwen templates (ignored).
            "chat_template_kwargs": {"enable_thinking": False},
        }
        owned = self._client is None
        http = self._http()
        try:
            last_err: Exception | None = None
            for attempt in range(self.max_retries + 1):
                t0 = time.perf_counter()
                try:
                    self.stats["calls"] += 1
                    resp = http.post("/v1/chat/completions", json=body)
                    self.stats["latency_ms"].append(
                        (time.perf_counter() - t0) * 1000.0)
                    if resp.status_code in (429, 500, 502, 503, 504):
                        last_err = ModelUnavailable(
                            f"HTTP {resp.status_code} from model endpoint")
                    elif resp.status_code != 200:
                        # 4xx (except 429) = our request is wrong; do not
                        # retry blindly, surface it
                        raise ModelUnavailable(
                            f"HTTP {resp.status_code}: "
                            f"{resp.text[:200]}")
                    else:
                        data = resp.json()
                        text = (data.get("choices") or [{}])[0].get(
                            "message", {}).get("content", "")
                        return parse_model_output(text, catalog_ids)
                except (httpx.TransportError, httpx.HTTPError) as exc:
                    last_err = exc
                    self.stats["failures"] += 1
                if attempt < self.max_retries:
                    self.stats["retries"] += 1
                    backoff = min(0.05 * (2 ** attempt), 1.0)
                    time.sleep(backoff + random.uniform(0, 0.02))
            raise ModelUnavailable(
                f"model unreachable after {self.max_retries + 1} attempts: "
                f"{last_err}")
        finally:
            if owned:
                http.close()
