-- JIT context engine - durable tier schema (PostgreSQL + pgvector).
-- Applied by storage.pg_durable.PostgresDurable.apply_schema() or manually:
--   psql "$JIT_PG_DSN" -f schema.sql
--
-- EMBEDDING_DIM: 1024 matches Qwen3-Embedding-0.6B (1024-dim) - the default
-- embedding model for catalog/block vectors. Change here AND in
-- compiler/catalog.py if a different embedder is used.

CREATE EXTENSION IF NOT EXISTS vector;

-- ---------------------------------------------------------------------------
-- workflows: one multi-agent workflow (groups per-agent runs; agents in a
-- workflow are rows in runs with workflow_id + agent_id set)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS workflows (
    workflow_id  TEXT PRIMARY KEY,
    task         TEXT NOT NULL DEFAULT '',
    framework    TEXT NOT NULL DEFAULT '',
    started_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_seen_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    status       TEXT NOT NULL DEFAULT 'open'
);

-- ---------------------------------------------------------------------------
-- runs: one logical agent run (chat session, crew kickoff, graph invocation,
-- or ONE agent inside a multi-agent workflow: run_id = workflow::agent)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS runs (
    run_id       TEXT PRIMARY KEY,
    workflow_id  TEXT NOT NULL DEFAULT '',   -- '' = single-agent run
    agent_id     TEXT NOT NULL DEFAULT '',   -- agent identity in the workflow
    agent_name   TEXT NOT NULL DEFAULT '',
    framework    TEXT NOT NULL DEFAULT '',
    started_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_seen_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    status       TEXT NOT NULL DEFAULT 'open'
);
-- idempotent upgrades for databases created before multi-agent support
ALTER TABLE runs ADD COLUMN IF NOT EXISTS workflow_id TEXT NOT NULL DEFAULT '';
ALTER TABLE runs ADD COLUMN IF NOT EXISTS agent_id TEXT NOT NULL DEFAULT '';
CREATE INDEX IF NOT EXISTS runs_workflow_idx ON runs (workflow_id);

-- ---------------------------------------------------------------------------
-- events: canonical agent-state events (payloads live in blobs; events carry
-- content-addressed refs only, mirroring gen_ai.*.messages_ref)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS events (
    run_id      TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    span_id     TEXT NOT NULL,
    trace_id    TEXT NOT NULL DEFAULT '',
    parent_span_id TEXT NOT NULL DEFAULT '',
    workflow_id TEXT NOT NULL DEFAULT '',
    agent_id    TEXT NOT NULL DEFAULT '',
    ts          TIMESTAMPTZ NOT NULL,
    framework   TEXT NOT NULL,
    operation   TEXT NOT NULL,
    kind        TEXT NOT NULL,
    name        TEXT NOT NULL DEFAULT '',
    status      TEXT NOT NULL DEFAULT 'ok',
    step_number INT,
    seq         INT NOT NULL DEFAULT 0,
    input_ref   TEXT NOT NULL DEFAULT '',
    output_ref  TEXT NOT NULL DEFAULT '',
    tokens_in   INT,
    tokens_out  INT,
    latency_ms  REAL,
    attrs       JSONB NOT NULL DEFAULT '{}'::jsonb,
    PRIMARY KEY (run_id, span_id)
);
-- idempotent upgrade for pre-multi-agent databases
ALTER TABLE events ADD COLUMN IF NOT EXISTS workflow_id TEXT NOT NULL DEFAULT '';
ALTER TABLE events ADD COLUMN IF NOT EXISTS agent_id TEXT NOT NULL DEFAULT '';
CREATE INDEX IF NOT EXISTS events_run_ts_idx ON events (run_id, ts);
CREATE INDEX IF NOT EXISTS events_run_step_idx ON events (run_id, step_number);
CREATE INDEX IF NOT EXISTS events_workflow_idx ON events (workflow_id);

-- ---------------------------------------------------------------------------
-- handoffs: control passed agent -> agent inside a workflow (full payload
-- lives in blobs under payload_ref; the engine forwards only a truncated
-- last_action_outcome to the receiving agent's step)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS handoffs (
    handoff_id  TEXT PRIMARY KEY,
    workflow_id TEXT NOT NULL,
    from_agent  TEXT NOT NULL,
    to_agent    TEXT NOT NULL,
    payload_ref TEXT NOT NULL DEFAULT '',
    is_error    BOOLEAN NOT NULL DEFAULT false,
    ts          TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS handoffs_workflow_idx ON handoffs (workflow_id, ts);

-- ---------------------------------------------------------------------------
-- blobs: content-addressed payload tier (sha256 refs from events)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS blobs (
    ref        TEXT PRIMARY KEY,
    content    TEXT NOT NULL,
    tokens     INT NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------------
-- memory_blocks: developer-controlled named memory blocks (Letta-style:
-- label + description + value; extended with scope / update_policy / phase
-- and temporal validity windows for contradiction resolution)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS memory_blocks (
    block_id      TEXT PRIMARY KEY,
    run_id        TEXT,                -- NULL = shared across runs
    entity_id     TEXT NOT NULL DEFAULT '',  -- '' = global/shared block
    name          TEXT NOT NULL,
    description   TEXT NOT NULL DEFAULT '',
    scope         TEXT NOT NULL DEFAULT 'global',   -- global|phase|step
    phase         TEXT,                -- required when scope = 'phase'
    update_policy TEXT NOT NULL DEFAULT 'auto',     -- auto|manual|frozen
    content       TEXT NOT NULL DEFAULT '',
    embedding     vector(1024),
    valid_from    TIMESTAMPTZ NOT NULL DEFAULT now(),
    valid_until   TIMESTAMPTZ,
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (run_id, name)
);
CREATE INDEX IF NOT EXISTS memory_blocks_emb_idx
    ON memory_blocks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS memory_blocks_name_idx
    ON memory_blocks (name) WHERE valid_until IS NULL;

-- ---------------------------------------------------------------------------
-- catalog_items: the indexed candidate catalog (tools / files / prompt
-- sections / docs) the selector model picks from per step
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS catalog_items (
    item_id     TEXT PRIMARY KEY,
    run_id      TEXT,                  -- NULL = tenant-global catalog
    entity_id   TEXT NOT NULL DEFAULT '',  -- '' = global/shared; personal
                                           -- items are visible ONLY to runs
                                           -- with the same entity_id
    kind        TEXT NOT NULL,         -- tool|file|prompt|doc|memory
    name        TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    tokens      INT NOT NULL DEFAULT 0,
    content     TEXT NOT NULL DEFAULT '',  -- full payload (what FETCH delivers)
    embedding   vector(1024),
    attrs       JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS catalog_items_emb_idx
    ON catalog_items USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS catalog_items_kind_idx ON catalog_items (kind);
CREATE INDEX IF NOT EXISTS catalog_items_run_idx ON catalog_items (run_id);
CREATE INDEX IF NOT EXISTS catalog_items_entity_idx ON catalog_items (entity_id);

-- ---------------------------------------------------------------------------
-- entities + entity isolation (personal isolation is a core contract:
-- entity-scoped rows are visible ONLY to runs with the same entity_id;
-- entity_id '' = global/shared. See storage/entity.py for the guard.)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS entities (
    entity_id      TEXT PRIMARY KEY,   -- 'e:' + sha256(normalized)[:16]
    canonical_name TEXT NOT NULL,
    aliases        JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX IF NOT EXISTS entities_canonical_idx
    ON entities (canonical_name);

-- idempotent entity-column upgrades for pre-entity databases
ALTER TABLE runs ADD COLUMN IF NOT EXISTS entity_id TEXT NOT NULL DEFAULT '';
ALTER TABLE memory_blocks ADD COLUMN IF NOT EXISTS entity_id TEXT NOT NULL DEFAULT '';
ALTER TABLE catalog_items ADD COLUMN IF NOT EXISTS entity_id TEXT NOT NULL DEFAULT '';
CREATE INDEX IF NOT EXISTS runs_entity_idx ON runs (entity_id);
CREATE INDEX IF NOT EXISTS memory_blocks_entity_idx
    ON memory_blocks (entity_id) WHERE valid_until IS NULL;
