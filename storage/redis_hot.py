"""Redis hot tier — live run state, per-run event stream, preload window.

Key layout (all keys namespaced under jit:):
    jit:run:{run_id}:events    Redis Stream   — canonical events (JSON)
    jit:run:{run_id}:current   Hash           — latest event + step summary
    jit:run:{run_id}:preload   String (JSON)  — predicted next-step selection
    jit:blob:{ref}             String         — payload blob (content-addressed)

TTLs: run keys expire JIT_RUN_TTL_S (default 86400) after last write; blob
keys JIT_BLOB_TTL_S (default 604800). This is the hot tier — everything is
also written through to the durable Postgres tier by the sink composition.

Real client only: this module talks to a real Redis via redis-py. It never
silently falls back to an in-process fake. If the server is unreachable the
caller gets ConnectionError — the composition root decides what to do.
"""
from __future__ import annotations

import json
import os
from typing import Any

import redis

from otel.canonical import CanonicalEvent

RUN_TTL_S = int(os.environ.get("JIT_RUN_TTL_S", "86400"))
BLOB_TTL_S = int(os.environ.get("JIT_BLOB_TTL_S", "604800"))
STREAM_MAXLEN = 10_000


def stream_key(run_id: str) -> str:
    return f"jit:run:{run_id}:events"


def current_key(run_id: str) -> str:
    return f"jit:run:{run_id}:current"


def preload_key(run_id: str) -> str:
    return f"jit:run:{run_id}:preload"


def blob_key(ref: str) -> str:
    return f"jit:blob:{ref}"


def event_to_json(ev: CanonicalEvent) -> str:
    """Deterministic serialization: sorted keys, compact separators."""
    return json.dumps(ev.model_dump(mode="json"), sort_keys=True,
                      separators=(",", ":"))


def event_from_json(s: str) -> CanonicalEvent:
    return CanonicalEvent.model_validate_json(s)


class RedisHotStore:
    """Hot-tier writer/reader over a real Redis connection."""

    def __init__(self, url: str | None = None, client: redis.Redis | None = None):
        self.client = client or redis.Redis.from_url(
            url or os.environ.get("JIT_REDIS_URL", "redis://localhost:6379/0"),
            decode_responses=True)

    def ping(self) -> bool:
        try:
            return bool(self.client.ping())
        except redis.RedisError:
            return False

    # ---- writes -------------------------------------------------------
    def append_event(self, ev: CanonicalEvent, payloads: dict[str, str]) -> None:
        pipe = self.client.pipeline()
        for field, content in payloads.items():
            ref = (ev.input_ref if field == "input"
                   else ev.output_ref if field == "output" else "")
            if ref:
                pipe.set(blob_key(ref), content, ex=BLOB_TTL_S)
        pipe.xadd(stream_key(ev.run_id),
                  {"event": event_to_json(ev)}, maxlen=STREAM_MAXLEN)
        pipe.hset(current_key(ev.run_id), mapping={
            "run_id": ev.run_id,
            "last_event": event_to_json(ev),
            "step_number": "" if ev.step_number is None else ev.step_number,
            "seq": ev.seq if ev.seq is not None else 0,
            "status": ev.status.value,
            "kind": ev.kind.value,
        })
        pipe.expire(stream_key(ev.run_id), RUN_TTL_S)
        pipe.expire(current_key(ev.run_id), RUN_TTL_S)
        pipe.execute()

    def set_preload(self, run_id: str, selection: dict[str, Any],
                    ttl_s: int = RUN_TTL_S) -> None:
        self.client.set(preload_key(run_id), json.dumps(selection), ex=ttl_s)

    def set_blob(self, ref: str, content: str,
                 ttl_s: int = BLOB_TTL_S) -> None:
        """(Re)write one content blob's hot copy — the write-back path of
        the tiered read-through (storage/tiered.py): a Redis miss that was
        served from Postgres rehydrates the hot tier with the SAME TTL
        policy as a first write, so the next read hits hot again."""
        self.client.set(blob_key(ref), content, ex=ttl_s)

    def del_preload(self, run_id: str) -> None:
        """Consume the preload window entry (one-shot swap-in)."""
        self.client.delete(preload_key(run_id))

    # ---- reads --------------------------------------------------------
    def get_current(self, run_id: str) -> CanonicalEvent | None:
        h = self.client.hgetall(current_key(run_id))
        if not h or "last_event" not in h:
            return None
        return event_from_json(h["last_event"])

    def get_preload(self, run_id: str) -> dict[str, Any] | None:
        raw = self.client.get(preload_key(run_id))
        if raw is None:
            return None
        try:
            val = json.loads(raw)
        except json.JSONDecodeError:
            return None
        return val if isinstance(val, dict) else None

    def recent_events(self, run_id: str, count: int = 50) -> list[CanonicalEvent]:
        entries = self.client.xrange(stream_key(run_id), count=count)
        out: list[CanonicalEvent] = []
        for _stream_id, fields in entries:
            raw = fields.get("event")
            if raw:
                out.append(event_from_json(raw))
        return out

    def get_blob(self, ref: str) -> str | None:
        return self.client.get(blob_key(ref))
