# Self hosting

The engine is a Python library that runs inside your agent's process. There
is no separate server to deploy. You add it to your project, and the only
things you might run beside it are Redis and Postgres if you want them.

## Run modes

| Mode | What to set | Good for |
|---|---|---|
| In memory | nothing | One process, small or medium data, trying it out |
| Redis hot cache | `JIT_REDIS_URL` | Faster repeat fetches, shared hot state |
| Postgres durable | `JIT_PG_DSN` | Keeping data across restarts |
| Redis + Postgres | both | The full setup: durable storage with a hot cache |

The same code runs in all four modes. Redis and Postgres are used through
read and write paths that check their own health and report honestly if a
service is missing.

## Starting the services

```
docker compose up -d
export JIT_REDIS_URL=redis://localhost:6379/0
export JIT_PG_DSN=postgresql://jit:jit@localhost:5432/jit
```

What the compose file starts:

- **Postgres 16 with pgvector**, user `jit`, password `jit`, database `jit`.
  The schema in `storage/schema.sql` is applied automatically on first start,
  so the database is ready when the container is up.
- **Redis 7** on the default port.

For a production setup, change the password, put both services on a private
network, and point `JIT_PG_DSN` at your managed instance if you have one. To
apply the schema manually somewhere else:

```
psql "$JIT_PG_DSN" -f storage/schema.sql
```

## All settings

| Variable | Default | What it does |
|---|---|---|
| `JIT_MODEL_URL` | not set | Base URL of your selection model endpoint |
| `JIT_MODEL_NAME` | `jit-selector-8b` | Model name sent with each call |
| `JIT_MODEL_KEY` | not set | Bearer key for the endpoint, if needed |
| `JIT_REDIS_URL` | not set | Redis for the hot tier |
| `JIT_PG_DSN` | not set | Postgres with pgvector for the durable tier |
| `JIT_BLOB_TTL_S` | 7 days | How long fetched content stays in Redis |
| `JIT_RUN_TTL_S` | 30 days | How long finished run state stays in Redis |

Copy `.env.example` to `.env` and fill in what you need. The code reads the
environment, so any way of setting these variables works.

## What is stored where

- **In memory**: the catalog, the policy, per run step state, and the warm
  guesses. Always present.
- **Redis**: copies of item content for fast repeat fetches, current run
  state, and the warm guess window. Safe to flush at any time. Everything in
  it can be rebuilt.
- **Postgres**: the durable record. Catalog content, runs, workflows, handoff
  notes, and page checksums. This is the source of truth when it is enabled.

The engine never modifies stored content in place. Fetches are always the
stored bytes, checked against their SHA-256 hashes.

## Data retention

A retention tool ships in `storage/retention.py`. It removes old runs and
archived content under rules that keep the guarantees intact:

```
python3 -m storage.retention --dry-run   # shows what it would do
python3 -m storage.retention --apply     # does it, in one transaction
```

It refuses to remove anything still referenced by a live run, a workflow, or
a handoff note. The dry run prints the plan first, so nothing surprises you.
Without `JIT_PG_DSN` set it exits without doing anything.

## Process layout

- One engine instance per process. It is cheap and holds no global state
  beyond its own catalog.
- Multiple processes can share one Redis and one Postgres. Redis carries the
  hot state between them.
- Store your catalog content (files, tool schemas, docs) as data your
  processes can read, and load them into the engine at startup, or enable the
  Postgres tier so content survives restarts without a reload step.

## Health and honesty

- Missing Redis: the engine says so and runs on the other tiers.
- Missing Postgres with only that tier configured: the engine says so. It does
  not pretend to have stored anything.
- Model down: the keyword picker covers selection and the run continues,
  with the failure counted in the stats.

The engine reports its own numbers: selection counts by source (model, warm
guess, keyword picker), latency per path, fetch and recall counts. Read them
from `engine.stats` and the per step results.
