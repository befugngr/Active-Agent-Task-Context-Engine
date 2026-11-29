"""External ref storage (pipeline stage 3).

Content-addressed, immutable blocks + versioned entities:
- `ref://<sha>` addressing (demand-paging handle held by agents),
- hot LRU tier + optional SQLite persistence,
- Graphiti-style temporal windows (valid_from / valid_until) for contradiction
  resolution: a new version supersedes the old one; history stays fetchable,
- Mem0-style entity linking: entity_key -> ordered version chain.

Invariant (unit-tested): a ref's content NEVER changes; `latest(entity)` always
returns the newest version; superseded versions carry valid_until.
"""
from __future__ import annotations

import hashlib
import sqlite3
import time
from collections import OrderedDict


class RefStore:
    def __init__(self, path: str | None = None, hot_capacity: int = 1024):
        self.hot: OrderedDict[str, dict] = OrderedDict()
        self.hot_capacity = hot_capacity
        self._by_ref: dict[str, dict] = {}
        self.entity_versions: dict[str, list[str]] = {}
        self.path = path
        self.db = None
        if path:
            self.db = sqlite3.connect(path)
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS blocks ("
                "ref TEXT PRIMARY KEY, entity TEXT, content TEXT, "
                "valid_from REAL, valid_until REAL, tokens INT)"
            )
            self.db.commit()
        self.stats = {"put": 0, "get": 0, "hot_hits": 0, "db_hits": 0,
                      "superseded": 0, "miss": 0}

    @staticmethod
    def _ref(content: str) -> str:
        return "ref:" + hashlib.sha256(content.encode()).hexdigest()[:20]

    def put(self, entity_key: str, content: str, tokens: int,
            meta: dict | None = None) -> str:
        """Write a new version of an entity; returns its content-addressed ref."""
        now = time.time()
        ref = self._ref(content)
        if ref not in self._by_ref:
            rec = {"entity": entity_key, "content": content, "tokens": tokens,
                   "valid_from": now, "valid_until": None, "meta": meta or {}}
            self._by_ref[ref] = rec
            self.hot[ref] = rec
            self.hot.move_to_end(ref)
            while len(self.hot) > self.hot_capacity:
                self.hot.popitem(last=False)
            self.stats["put"] += 1
            if self.db:
                self.db.execute(
                    "INSERT OR REPLACE INTO blocks VALUES (?,?,?,?,?,?)",
                    (ref, entity_key, content, now, None, tokens))
                self.db.commit()
        vers = self.entity_versions.setdefault(entity_key, [])
        if not vers or vers[-1] != ref:
            if vers:  # temporal window: previous version becomes non-current
                self._by_ref[vers[-1]]["valid_until"] = now
                self.stats["superseded"] += 1
            vers.append(ref)
        return ref

    def get(self, ref: str) -> tuple[str, dict] | None:
        self.stats["get"] += 1
        rec = self.hot.get(ref)
        if rec is not None:
            self.hot.move_to_end(ref)
            self.stats["hot_hits"] += 1
        else:
            rec = self._by_ref.get(ref)
            if rec is None and self.db:
                row = self.db.execute(
                    "SELECT ref, entity, content, valid_from, valid_until, tokens "
                    "FROM blocks WHERE ref=?", (ref,)).fetchone()
                if row:
                    rec = {"entity": row[1], "content": row[2],
                           "valid_from": row[3], "valid_until": row[4],
                           "tokens": row[5], "meta": {}}
                    self.stats["db_hits"] += 1
            if rec is not None:
                self.hot[ref] = rec
            else:
                self.stats["miss"] += 1
                return None
        meta = dict(rec["meta"])
        meta.update({"entity": rec["entity"], "tokens": rec["tokens"],
                     "valid_from": rec["valid_from"],
                     "valid_until": rec["valid_until"]})
        return rec["content"], meta

    def latest(self, entity_key: str) -> str | None:
        vers = self.entity_versions.get(entity_key)
        return vers[-1] if vers else None

    def is_latest(self, ref: str) -> bool:
        rec = self._by_ref.get(ref)
        if rec is None:
            return False
        return self.latest(rec["entity"]) == ref

    def history(self, entity_key: str) -> list[str]:
        return list(self.entity_versions.get(entity_key, []))
