"""T2 backends — implementations of engine.ports.T2Router.

Two interchangeable routers, one shared prompt contract (model/contract.py):

  OpenAICompatBackend any OpenAI-compatible endpoint — the user's fine-tuned
                      3B behind vLLM (see model/train/serve.md)
  AlwaysAbstain       deterministic abstain (tests / T2-off ablation)

Every backend FAILS SAFE: any error, timeout, malformed output, or invalid
id returns None (abstain) — the deterministic T0 tier always covers recall.
"""
from __future__ import annotations

from pathlib import Path

from .contract import build_router_messages, parse_ranking


class AlwaysAbstain:
    def route(self, ctx: dict) -> list | None:
        return None


def load_router_config(path: str | None = None) -> dict:
    """Read model/router_config.json (the user's pluggable model endpoint).
    Missing file -> disabled defaults."""
    import json
    cfg_path = Path(path) if path else Path(__file__).resolve().parent / \
        "router_config.json"
    if not cfg_path.exists():
        return {"enabled": False}
    cfg = json.loads(cfg_path.read_text())
    cfg.pop("_comment", None)
    return cfg


class OpenAICompatBackend:
    """User's fine-tuned 3B behind vLLM / any OpenAI-compatible endpoint.

    Serve (see model/train/serve.md):
      vllm serve <base-or-adapter> --enable-prefix-caching \\
          --max-model-len 8192 --tool-call-parser qwen3_coder
    """

    def __init__(self, base_url, model, api_key="EMPTY", timeout_s=2.0, k=3):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.key = api_key
        self.timeout = timeout_s
        self.k = k
        self.calls = 0
        self.errors = 0

    def route(self, ctx: dict) -> list | None:
        import requests  # lazy: only needed when a live endpoint is set
        self.calls += 1
        try:
            r = requests.post(
                f"{self.base_url}/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.key}"},
                json={
                    "model": self.model, "temperature": 0.0,
                    "max_tokens": 120,
                    "messages": build_router_messages(
                        ctx, ctx.get("candidate_meta")),
                },
                timeout=self.timeout,
            )
            r.raise_for_status()
            txt = r.json()["choices"][0]["message"]["content"].strip()
            return parse_ranking(txt, ctx.get("candidates", []), k=self.k)
        except Exception:
            self.errors += 1
            return None  # fail-safe abstain -> T0 closure still guarantees recall

    @classmethod
    def from_config(cls, path: str | None = None):
        """Build from model/router_config.json (see router_config.example.json).
        Returns None when disabled/missing — callers then run fully
        modelless."""
        cfg = load_router_config(path)
        if not cfg.get("enabled"):
            return None
        return cls(cfg["base_url"], cfg["model"],
                   api_key=cfg.get("api_key", "EMPTY"),
                   timeout_s=cfg.get("timeout_s", 2.0))
