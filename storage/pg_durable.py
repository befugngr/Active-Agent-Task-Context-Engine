"""Durable tier — PostgreSQL with pgvector (Supabase / Neon / self-hosted).

Real client only (psycopg2). Connection string comes from JIT_PG_DSN. When
the DSN is absent or the server unreachable, constructor/operations raise —
no silent fake fallback. Integration tests skip honestly without a server.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from otel.canonical import CanonicalEvent

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


class PostgresDurableStore:
    def __init__(self, dsn: str | None = None):
        try:
            import psycopg2
        except ImportError as exc:  # pragma: no cover - env-dependent
            raise RuntimeError(
                "psycopg2 is required for the durable tier "
                "(pip install psycopg2-binary)") from exc
        self.dsn = dsn or os.environ.get("JIT_PG_DSN", "")
        if not self.dsn:
            raise RuntimeError(
                "JIT_PG_DSN is not set; the durable tier needs a real "
                "Postgres with pgvector (Supabase/Neon connection string)")
        self.conn = psycopg2.connect(self.dsn)
        self.conn.autocommit = True

    def apply_schema(self) -> None:
        sql = SCHEMA_PATH.read_text()
        cur = self.conn.cursor()
        cur.execute(sql)
        cur.close()

    # ---- writes -------------------------------------------------------
    def upsert_run(self, run_id: str, agent_name: str, framework: str,
                   workflow_id: str = "", agent_id: str = "") -> None:
        cur = self.conn.cursor()
        cur.execute(
            "INSERT INTO runs (run_id, workflow_id, agent_id, agent_name, "
            "framework) VALUES (%s, %s, %s, %s, %s) "
            "ON CONFLICT (run_id) DO UPDATE SET last_seen_at = now()",
            (run_id, workflow_id, agent_id, agent_name, framework))
        cur.close()

    def upsert_workflow(self, workflow_id: str, task: str,
                        framework: str = "") -> None:
        """Persist a multi-agent workflow (groups per-agent runs)."""
        cur = self.conn.cursor()
        cur.execute(
            "INSERT INTO workflows (workflow_id, task, framework) "
            "VALUES (%s, %s, %s) "
            "ON CONFLICT (workflow_id) DO UPDATE SET last_seen_at = now()",
            (workflow_id, task, framework))
        cur.close()

    def write_event(self, ev: CanonicalEvent) -> None:
        self.upsert_run(ev.run_id, ev.agent_name, ev.framework.value,
                        workflow_id=ev.workflow_id, agent_id=ev.agent_id)
        cur = self.conn.cursor()
        cur.execute(
            "INSERT INTO events (run_id, span_id, trace_id, parent_span_id, "
            "workflow_id, agent_id, "
            "ts, framework, operation, kind, name, status, step_number, seq, "
            "input_ref, output_ref, tokens_in, tokens_out, latency_ms, attrs) "
            "VALUES (%s,%s,%s,%s,%s,%s,to_timestamp(%s),%s,%s,%s,%s,%s,%s,%s,"
            "%s,%s,%s,%s,%s,%s) "
            "ON CONFLICT (run_id, span_id) DO NOTHING",
            (ev.run_id, ev.span_id, ev.trace_id, ev.parent_span_id,
             ev.workflow_id, ev.agent_id,
             ev.ts, ev.framework.value, ev.operation.value, ev.kind.value,
             ev.name, ev.status.value, ev.step_number,
             ev.seq or 0, ev.input_ref, ev.output_ref,
             ev.tokens_in, ev.tokens_out, ev.latency_ms,
             json.dumps(ev.attributes)))
        cur.close()

    def write_handoff(self, *, handoff_id: str, workflow_id: str,
                      from_agent: str, to_agent: str,
                      is_error: bool = False, payload_ref: str = "",
                      ts: float | None = None) -> None:
        """Persist a handoff record. The full payload content goes to blobs
        separately (write_blob) and is referenced by payload_ref — events
        and handoffs carry refs only, mirroring gen_ai.*.messages_ref."""
        cur = self.conn.cursor()
        cur.execute(
            "INSERT INTO handoffs (handoff_id, workflow_id, from_agent, "
            "to_agent, payload_ref, is_error, ts) "
            "VALUES (%s,%s,%s,%s,%s,%s,to_timestamp(%s)) "
            "ON CONFLICT (handoff_id) DO NOTHING",
            (handoff_id, workflow_id, from_agent, to_agent, payload_ref,
             is_error, ts if ts is not None else time.time()))
        cur.close()

    def write_blob(self, ref: str, content: str, tokens: int) -> None:
        cur = self.conn.cursor()
        cur.execute(
            "INSERT INTO blobs (ref, content, tokens) VALUES (%s, %s, %s) "
            "ON CONFLICT (ref) DO NOTHING", (ref, content, tokens))
        cur.close()

    def write_memory_block(self, *, block_id: str, name: str,
                           description: str = "", scope: str = "global",
                           phase: str | None = None,
                           update_policy: str = "auto", content: str = "",
                           run_id: str | None = None,
                           entity_id: str = "",
                           embedding: list[float] | None = None) -> None:
        """Insert a memory block version. entity_id '' = global/shared;
           supersession is scoped to (run_id, entity_id, name) so the same
           block name under DIFFERENT entities never supersedes itself
           across the isolation boundary (personal isolation)."""
        cur = self.conn.cursor()
        emb = "[%s]" % ",".join(f"{x:.6f}" for x in embedding) if embedding else None
        # temporal supersession: previous version of the same named block
        # IN THE SAME ENTITY SCOPE gets valid_until = now() (Graphiti-style
        # fact succession)
        cur.execute(
            "UPDATE memory_blocks SET valid_until = now() "
            "WHERE run_id IS NOT DISTINCT FROM %s AND entity_id = %s "
            "AND name = %s AND valid_until IS NULL",
            (run_id, entity_id, name))
        cur.execute(
            "INSERT INTO memory_blocks (block_id, run_id, entity_id, name, "
            "description, scope, phase, update_policy, content, embedding) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (block_id, run_id, entity_id, name, description, scope, phase,
             update_policy, content, emb))
        cur.close()

    # ---- reads --------------------------------------------------------
    def read_blob(self, ref: str) -> tuple[str, int] | None:
        """Read one content blob back from the durable tier (the
        fallback source when the Redis hot copy has expired or was
        evicted). Returns (content, tokens) or None when the ref is
        unknown — an honest miss, never a fake."""
        cur = self.conn.cursor()
        cur.execute("SELECT content, tokens FROM blobs WHERE ref=%s",
                    (ref,))
        row = cur.fetchone()
        cur.close()
        if row is None:
            return None
        return str(row[0]), int(row[1] or 0)

    def upsert_catalog_item(self, *, item_id: str, kind: str, name: str,
                            description: str = "", tokens: int = 0,
                            content: str = "", run_id: str | None = None,
                            entity_id: str = "",
                            embedding: list[float] | None = None) -> None:
        """Persist a catalog item WITH its full payload content (what the
        engine's FETCH step delivers into the agent context). entity_id ''
        = global/shared; a set entity_id scopes the item to that person."""
        cur = self.conn.cursor()
        emb = "[%s]" % ",".join(f"{x:.6f}" for x in embedding) if embedding else None
        cur.execute(
            "INSERT INTO catalog_items (item_id, run_id, entity_id, kind, "
            "name, description, tokens, content, embedding) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) "
            "ON CONFLICT (item_id) DO UPDATE SET kind=EXCLUDED.kind, "
            "name=EXCLUDED.name, description=EXCLUDED.description, "
            "tokens=EXCLUDED.tokens, content=EXCLUDED.content, "
            "entity_id=EXCLUDED.entity_id, "
            "embedding=EXCLUDED.embedding, updated_at=now()",
            (item_id, run_id, entity_id, kind, name, description, tokens,
             content, emb))
        cur.close()

    def get_catalog_items(self, item_ids: list[str]) -> list[dict]:
        """Fetch catalog items (metadata + content) by exact id — the
        durable-tier FETCH path for the engine."""
        if not item_ids:
            return []
        cur = self.conn.cursor()
        cur.execute(
            "SELECT item_id, kind, name, description, tokens, content "
            "FROM catalog_items WHERE item_id = ANY(%s)", (list(item_ids),))
        rows = cur.fetchall()
        cur.close()
        return [{"item_id": r[0], "kind": r[1], "name": r[2],
                 "description": r[3], "tokens": r[4], "content": r[5]}
                for r in rows]

    def catalog_items_for_entity(self, entity_id: str) -> list[dict]:
        """The entity's OWN items plus global ('') items, with content —
        the isolation guard applied at the query level. Another person's
        items are structurally absent."""
        cur = self.conn.cursor()
        cur.execute(
            "SELECT item_id, kind, name, description, tokens, content, "
            "entity_id FROM catalog_items "
            "WHERE entity_id = '' OR entity_id = %s ORDER BY item_id",
            (entity_id,))
        rows = cur.fetchall()
        cur.close()
        return [{"item_id": r[0], "kind": r[1], "name": r[2],
                 "description": r[3], "tokens": r[4], "content": r[5],
                 "entity_id": r[6]} for r in rows]

    def search_catalog(self, query_embedding: list[float], k: int = 25,
                       kinds: list[str] | None = None,
                       entity_id: str = "") -> list[dict]:
        """ANN search, entity-scoped: with entity_id set, only that entity's
        items plus global ('') items are candidates — the isolation guard
        applied at the query level, so a personal item of ANOTHER entity can
        never even rank."""
        cur = self.conn.cursor()
        emb = "[%s]" % ",".join(f"{x:.6f}" for x in query_embedding)
        conds = ["(entity_id = '' OR entity_id = %s)"]
        params: list = [entity_id, emb]
        if kinds:
            conds.append("kind = ANY(%s)")
            params.append(kinds)
        where = " AND ".join(conds)
        cur.execute(
            f"SELECT item_id, kind, name, description, tokens, "
            f"1 - (embedding <=> %s::vector) AS score "
            f"FROM catalog_items WHERE {where} "
            f"ORDER BY embedding <=> %s::vector LIMIT %s",
            (*params, emb, k))
        rows = cur.fetchall()
        cur.close()
        return [{"item_id": r[0], "kind": r[1], "name": r[2],
                 "description": r[3], "tokens": r[4], "score": float(r[5])}
                for r in rows]

    def active_memory_blocks(self, run_id: str | None = None,
                             entity_id: str = "") -> list[dict]:
        """Active (valid_until IS NULL) blocks for a run, entity-scoped:
        global ('') blocks + the entity's own blocks. Another person's
        blocks are structurally absent from the result."""
        cur = self.conn.cursor()
        cur.execute(
            "SELECT block_id, name, description, scope, phase, "
            "update_policy, content, entity_id FROM memory_blocks "
            "WHERE valid_until IS NULL AND run_id IS NOT DISTINCT FROM %s "
            "AND (entity_id = '' OR entity_id = %s) "
            "ORDER BY name", (run_id, entity_id))
        rows = cur.fetchall()
        cur.close()
        return [{"block_id": r[0], "name": r[1], "description": r[2],
                 "scope": r[3], "phase": r[4], "update_policy": r[5],
                 "content": r[6], "entity_id": r[7]} for r in rows]

    # ---- entities (personal-isolation registry) -----------------------
    def upsert_entity(self, entity_id: str, canonical_name: str,
                      aliases: list[str] | None = None) -> None:
        cur = self.conn.cursor()
        cur.execute(
            "INSERT INTO entities (entity_id, canonical_name, aliases) "
            "VALUES (%s, %s, %s) "
            "ON CONFLICT (entity_id) DO UPDATE SET "
            "aliases = EXCLUDED.aliases",
            (entity_id, canonical_name, json.dumps(aliases or [])))
        cur.close()

    def get_entities(self) -> list[dict]:
        cur = self.conn.cursor()
        cur.execute(
            "SELECT entity_id, canonical_name, aliases FROM entities "
            "ORDER BY canonical_name")
        rows = cur.fetchall()
        cur.close()
        out = []
        for r in rows:
            try:
                aliases = json.loads(r[2]) if r[2] else []
            except ValueError:
                aliases = []
            out.append({"entity_id": r[0], "canonical_name": r[1],
                        "aliases": aliases})
        return out

    def close(self) -> None:
        self.conn.close()
