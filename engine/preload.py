"""Preload window — the swap-in mechanism that hides model latency.

During step N's selection call the model returns, in the SAME response, the
items step N+1 will need (preload_next). The engine stores them here, tagged
with the step number they were predicted for and the user-intent digest they
were predicted under. When step N+1 begins, the window is SWAPPED IN: the
context is assembled from the prediction with ZERO model latency on the
critical path.

Deterministic guards (microseconds, no model call) invalidate a prediction
and force the cold path when the world changed under it:
  - step mismatch: the entry was predicted for a different step number
  - intent change: the user message digest differs (the ask changed mid-run)
  - error pivot:  the previous step ended in an error — recovery pivots are
                  exactly where predictions fail (scenario kind:
                  error-recovery)

Backends (both REAL — the choice is deployment topology, never a mock):
  - Redis via storage.redis_hot.RedisHotStore when a hot tier is configured
    (cross-process: engine instances on many workers share the window)
  - embedded in-process dict with TTL (single-process deployments, and the
    validation harness)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from storage.redis_hot import RedisHotStore

WINDOW_TTL_S = 3600.0


@dataclass
class PreloadEntry:
    run_id: str
    predicted_for_step: int
    include: list[str] = field(default_factory=list)
    rationale: str = ""
    user_message_digest: str = ""
    created_ts: float = field(default_factory=time.time)


@dataclass
class TakeResult:
    entry: PreloadEntry | None = None
    outcome: str = "miss"      # hit | miss | guard_step | guard_intent | guard_error | guard_ttl


class PreloadWindow:
    def __init__(self, hot_store: RedisHotStore | None = None,
                 ttl_s: float = WINDOW_TTL_S):
        self.hot = hot_store
        self.ttl_s = ttl_s
        self._emb: dict[str, PreloadEntry] = {}
        self.stats = {"stored": 0, "hits": 0, "misses": 0,
                      "guard_step": 0, "guard_intent": 0, "guard_error": 0,
                      "guard_ttl": 0}

    # ---- write ---------------------------------------------------------
    def put(self, run_id: str, predicted_for_step: int, include: list[str],
            rationale: str, user_message_digest: str) -> PreloadEntry:
        entry = PreloadEntry(run_id=run_id,
                             predicted_for_step=predicted_for_step,
                             include=list(dict.fromkeys(include)),
                             rationale=rationale[:300],
                             user_message_digest=user_message_digest)
        if self.hot is not None:
            self.hot.set_preload(run_id, {
                "predicted_for_step": entry.predicted_for_step,
                "include": entry.include,
                "rationale": entry.rationale,
                "user_message_digest": entry.user_message_digest,
                "created_ts": entry.created_ts,
            })
        else:
            self._emb[run_id] = entry
        self.stats["stored"] += 1
        return entry

    # ---- read + consume -------------------------------------------------
    def take(self, run_id: str, step_number: int,
             user_message_digest: str, last_was_error: bool) -> TakeResult:
        entry = self._load(run_id)
        if entry is None:
            self.stats["misses"] += 1
            return TakeResult(None, "miss")
        if entry.predicted_for_step != step_number:
            self.stats["guard_step"] += 1
            return TakeResult(None, "guard_step")
        if entry.user_message_digest != user_message_digest:
            self.stats["guard_intent"] += 1
            return TakeResult(None, "guard_intent")
        if last_was_error:
            self.stats["guard_error"] += 1
            return TakeResult(None, "guard_error")
        if time.time() - entry.created_ts > self.ttl_s:
            self.stats["guard_ttl"] += 1
            return TakeResult(None, "guard_ttl")
        self._consume(run_id)
        self.stats["hits"] += 1
        return TakeResult(entry, "hit")

    def _load(self, run_id: str) -> PreloadEntry | None:
        if self.hot is not None:
            raw = self.hot.get_preload(run_id)
            if not raw:
                return None
            try:
                return PreloadEntry(
                    run_id=run_id,
                    predicted_for_step=int(raw["predicted_for_step"]),
                    include=list(raw.get("include", [])),
                    rationale=str(raw.get("rationale", "")),
                    user_message_digest=str(raw.get("user_message_digest", "")),
                    created_ts=float(raw.get("created_ts", 0.0)))
            except (KeyError, TypeError, ValueError):
                return None
        return self._emb.get(run_id)

    def _consume(self, run_id: str) -> None:
        """A hit is one-shot: the prediction is consumed on swap-in so it can
        never be served twice."""
        if self.hot is not None:
            self.hot.del_preload(run_id)
        else:
            self._emb.pop(run_id, None)
