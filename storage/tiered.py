"""Tiered read-through store — Redis hot tier with Postgres fallback.

DEFECT #17 ("reading behavior on a missing fast-copy item isn't
defined"), fixed 2026-11-18. Before this module, a Redis blob read that
missed (TTL expiry, eviction, restart) returned None and NOTHING in the
codebase consulted Postgres — the durable tier had no blob READ at all.
A live run could lose access to bytes that were safely persisted.

The composition follows the CPU-cache read-through pattern (the same
shape as a cache-miss fill in OS paging): a hot miss is served from the
durable tier AND the hot copy is rehydrated with the same TTL policy as
a first write (write-back fill), so the miss is paid at most once per
TTL window. A miss on BOTH tiers is an honest None — unknown refs are
never faked.

Scope (explicit): content blobs only. The engine's live loop runs on
in-process state; cross-process readers of run CURRENT/EVENT data stay
on Redis (run keys carry their own TTLs and Postgres keeps the full
event audit trail via the write-through sink). The preload window is
deliberately NOT tiered: it is a latency optimization, a Redis miss
just forces the cold path — safe by design.

Real clients only (same discipline as redis_hot / pg_durable): the
constructor takes live RedisHotStore / PostgresDurableStore instances.
A Redis CONNECTION ERROR (server down) does not fake a miss either: the
read still tries the durable tier, but a durable error surfaces to the
caller. Rehydration is best-effort — serving the bytes matters more
than restoring the cache.
"""
from __future__ import annotations

from typing import Protocol

import redis

from .pg_durable import PostgresDurableStore
from .redis_hot import RedisHotStore


class _HotLike(Protocol):
    def get_blob(self, ref: str) -> str | None: ...
    def set_blob(self, ref: str, content: str,
                 ttl_s: int = 604800) -> None: ...


class _DurableLike(Protocol):
    def read_blob(self, ref: str) -> tuple[str, int] | None: ...


class TieredStore:
    """get_blob(ref): hot -> durable -> honest None, with write-back."""

    def __init__(self, hot: RedisHotStore | _HotLike,
                 durable: PostgresDurableStore | _DurableLike):
        self.hot = hot
        self.durable = durable
        self.stats = {"hot_hits": 0, "fallback_hits": 0, "misses": 0,
                      "rehydrated": 0, "hot_unavailable": 0,
                      "rehydrate_failed": 0}

    def get_blob(self, ref: str) -> str | None:
        """Read one content-addressed blob through the tiers.

        - Redis hit: served from hot (LRU/TTL fresh), counted.
        - Redis miss: Postgres serves; the hot copy is rehydrated with
          the standard blob TTL (best effort — a rehydration failure is
          counted, never raised; the bytes were already served).
        - Both miss: None (the ref genuinely never existed, or was
          purged from both tiers — honest, never faked).
        - Redis UNREACHABLE: treated as an unavailable cache, not a
          miss: the durable tier still serves, counted separately.
        """
        try:
            v = self.hot.get_blob(ref)
        except redis.RedisError:
            self.stats["hot_unavailable"] += 1
            v = None
        if v is not None:
            self.stats["hot_hits"] += 1
            return v
        row = self.durable.read_blob(ref)
        if row is None:
            self.stats["misses"] += 1
            return None
        self.stats["fallback_hits"] += 1
        try:
            self.hot.set_blob(ref, row[0])
            self.stats["rehydrated"] += 1
        except redis.RedisError:
            self.stats["rehydrate_failed"] += 1
        return row[0]
