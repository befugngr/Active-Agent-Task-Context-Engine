# JIT Context Engine

**Unlimited memory for your agent. A prompt that never grows past the cap.**

The engine is a context runtime for AI agents. It owns the active working
context of your agent's task — the prompt the agent is actually reading at
each step — while everything the task might ever need sits in an indexed,
checksummed store behind it. Each step, the agent sees a short menu of what
exists. The exact original text of an item arrives at the moment the step
needs it, byte for byte. Nothing is ever summarized, truncated, or silently
dropped to make room.

JIT means just in time. Context is not stuffed into the prompt up front, and
it is not retrieved by similarity guesswork. The agent always knows what
exists, and the exact original of anything is one fetch away.

It runs with no AI model at all, with any OpenAI compatible model, or with
your own fine-tuned selector. The original build fine-tuned Qwen3 8B with
QLoRA; the full training pipeline and the dataset are included.

## The problem it solves

Every agent project hits the same wall. You give the agent documents, tool
schemas, prompts, and past notes, and the prompt grows until you are forced
into one of three bad trades:

1. **Cut things out.** The agent stops knowing what it owns. Wrong answers
   stop being model failures and become inventory failures: the fact was in
   your store, just not in the window.
2. **Summarize to save space.** A summary is lossy exactly once — the one
   time it drops the detail that mattered. You never find out which one.
3. **Retrieve with RAG.** The retriever hands back a similar-looking chunk,
   the agent cannot tell it apart from the right one, and it confidently
   works from the wrong text.

All three fail the same way: the moment the agent needs the exact original,
the exact original is gone.

There is a fourth problem that hides behind a big context window. Past
roughly 30k-50k live tokens, model recall of the middle of a prompt degrades
sharply even when the window technically fits a million tokens. A prompt can
be "within the window" and still effectively unread.

This engine refuses all four. Memory scales with everything you store. The
prompt stays under a hard cap you set. The exact original text of any item is
always reachable, verified by hash, at any point in any step.

## How it works

### What you load

An item is text with an id, a kind (tool, file, prompt, doc, or memory), a
name, a one-line description, and the full content. Items never change once
stored. A policy adds the rules around them: memory blocks (persona, shared
notes), `always_keep` (forced in every step), `never_include` (banned from
every step, no exceptions), and phase rules (an item only during certain
phases of work).

### How the engine sees your agent

You do not rewrite your agent. The engine listens to the OpenTelemetry spans
your framework already emits — LangGraph, LlamaIndex, CrewAI, AutoGen, the
OpenAI Agents SDK, or plain custom agents. When a step boundary arrives (a
new user message, the next node of a graph, the next turn), the engine runs
one cycle.

### The cycle, stage by stage

1. **Wipe.** The step context is rebuilt from zero every step. Nothing
   survives from the previous step unless it is picked again. No hidden
   carry-over state; behavior is predictable and testable.
2. **Swap-in.** The previous step's model call already returned a guess for
   this step's needs, free, in the same response. If the guess is valid —
   the step number matches, the user's ask did not change, the last step did
   not end in an error, the guess has not gone stale — it is swapped in with
   **zero model latency**. Recovery steps after an error always take the
   slow path on purpose: that is exactly where predictions fail.
3. **Select.** The only model call: the selector reads the menu — item ids,
   kinds, names, and one-line descriptions, **never full content** — plus
   the user message, the phase, and the previous step's outcome. It returns
   strict JSON: the ids this step needs, a small guess at the next step, and
   a one-line rationale. Ids outside the catalog are hallucinations; they
   are stripped and reported, never passed on. With more than 30 items
   visible, a deterministic pre-filter first ranks the whole visible set
   against the request plus the last outcome and shows the top 25; the menu
   shifts as the task moves along. Developer-forced items and scoped memory
   blocks always bypass the cap. With no model attached, the engine runs a
   deterministic path: scoped memory blocks plus `always_keep`, zero calls,
   zero keys.
4. **Enforce.** Your policy wins, no matter what anyone picked.
   `never_include` items are removed even if the model, a memory block, or
   `always_keep` itself asked for them — the conflict is reported, not
   resolved silently. `always_keep` items are forced in. Phase rules apply.
   The model never gets the final word on anything.
5. **Fetch.** Every picked item is read from the store in full text and
   re-verified against its stored SHA-256. An item larger than one page
   (2,048 tokens by default) never enters the prompt as a blob: it arrives
   as a ledger line — id, kind, name, SHA-256, page count, token count —
   plus its first page. The pages rejoin into the original byte for byte,
   and every page fetch is re-hashed on the way out.
6. **Assemble.** The prompt pieces go together in a fixed order: header,
   ledger, pages, small items, drop notice, current turn. The ledger sits at
   the top and the current turn at the very end, because models read the
   edges of a prompt more reliably than the middle. The whole thing is
   capped at your budget (24,576 tokens by default, deliberately below the
   ~30k degradation onset). Over budget, the engine drops pages first, then
   whole items, least relevant to the current step first. Bytes are never
   edited to fit.
7. **Preload.** The next-step guess is stored for the following step. It
   came from the same response, so it costs nothing.
8. **Recall.** At any point mid-step, the agent can pull back what it is
   missing: `fetch_hidden_context(id)` returns the exact stored text;
   `fetch_pages(id, [n, ...])` returns exact page slices of a large item;
   `fetch_trimmed_manifest()` lists everything any guard ever dropped;
   `fetch_overflow_manifest()` lists everything that ranked but did not make
   the menu; `search_visible(query)` re-ranks the whole visible set against
   a fresh query. Recalls count against the same budget, and the engine
   makes room by dropping pages — never by editing bytes.

Nothing disappears silently. Every id any guard removes is **named in the
prompt** with its recovery verb, because an agent cannot ask for something
it does not know exists. A privacy item (`never_include`) is the one
exception by design: it is refused everywhere, including the fetch back
door.

Two more mechanisms keep the prompt honest. A bounded recency window carries
the last few step outcomes so the agent keeps its short-term thread without
a transcript. And a zero-evidence verifier demotes reference material that
has no evidence in the turn — and none in the selector's own rationale — to
a single ledger line; measured against real past decisions, it made zero
gold mistakes.

## What it guarantees

These are enforced in code, not aspirations:

- **No summaries, ever.** Content is served exactly as stored, or pointed
  to. Pages of a big item rejoin into the original text, byte for byte.
- **Checksums on everything.** Each item gets a SHA-256 when stored; every
  fetch is checked against it. Each page of a big item is checked too. A
  corrupted byte fails loudly, never silently.
- **Nothing disappears silently.** If the budget forces a drop, the prompt
  names exactly what was dropped, and the agent can fetch it back.
- **Big documents stay whole.** Anything larger than one page enters as a
  ledger line plus its first page. The rest loads page by page, exact bytes.
- **A privacy list that cannot be bypassed.** `never_include` items cannot
  enter the prompt, not through the model, not through a memory block, not
  through the fetch back door.
- **No hard dependency on a model.** With no model, the deterministic path
  runs the agent. If a model call fails, times out, or returns garbage,
  that step falls back to the deterministic path and the agent keeps
  running.
- **A hard cap per step.** The assembled prompt stays under your budget
  (24,576 tokens by default). Always.
- **Personal isolation.** Runs scoped to an entity never see another
  entity's items — not off-menu, not on fetch: cross-entity items never
  enter the candidate window at all, and recall refusals are loud and
  counted.

## The model is optional — and small

The selector's whole world is the menu. It reads ids and one-line
descriptions, never documents, so the call stays small and cheap and a
local model is usually good enough. Three ways to run, same code in all
cases, chosen by environment variables:

1. **No model.** Set nothing. Fully deterministic, zero calls, zero keys.
2. **Any OpenAI compatible endpoint.** vLLM, Ollama, LM Studio, llama.cpp,
   and most hosted APIs.

```
export JIT_MODEL_URL=http://localhost:11434/v1
export JIT_MODEL_NAME=qwen3:8b
python3 examples/with_custom_model.py
```

Set `JIT_MODEL_KEY` too if your endpoint needs a key. A failing model
cannot stall the agent: retries with backoff, then the deterministic path
takes the step and the failure is counted.

3. **Your own fine-tuned selector.** The original build fine-tuned Qwen3 8B
   with QLoRA to read the menu and return ids. The training pipeline and
   the dataset are in `training/`; point `JIT_MODEL_URL` at the served
   model. The prompt the selector sees is frozen and hash-pinned, so what
   the fine-tune learned is exactly what serving sends.

Full setup recipes are in [docs/connect-a-model.md](docs/connect-a-model.md).

## Plugging in your agent

The engine is driven by OpenTelemetry spans, so your agent keeps its
framework, its tools, and its code:

```python
from opentelemetry.sdk.trace import TracerProvider
from otel import install

provider = TracerProvider()
install(engine.ingest_event, tracer_provider=provider)
```

Adapters for the common frameworks are in `otel/mappings/`. If your
framework has no tracing, `otel/mappings/custom.py` shows how to emit the
needed spans yourself in about twenty lines.

## Storage

Three modes, chosen by environment variables, same code in all cases:

- Set nothing: everything runs in memory. Fine for one process and small or
  medium data.
- `JIT_REDIS_URL`: Redis as a hot cache (also lets many engine workers share
  preload windows).
- `JIT_PG_DSN`: Postgres with pgvector as durable storage.

```
docker compose up -d
export JIT_REDIS_URL=redis://localhost:6379/0
export JIT_PG_DSN=postgresql://jit:jit@localhost:5432/jit
```

The compose file starts Redis and Postgres with the schema already applied.
Details and the data retention tool are in
[docs/self-hosting.md](docs/self-hosting.md).

## Multi-agent

One engine serves a whole crew. Each agent gets its own isolated run — its
own context, preload window, and history — so one agent's items can never
bleed into another's. On top of that:

- **Handoffs in full text.** An agent can pass a note to another agent; the
  note is stored as a full item in the receiving agent's catalog, readable
  in exact text at any point. An error note also forces the receiving agent
  to stop trusting warm guesses for one step.
- **Shared memory blocks.** Blocks shared by the whole crew. Because the
  compiler wipes and re-reads block content every step, an update is visible
  to every agent on its very next step.
- **Peer summaries.** Each agent sees one-line summaries of what the others
  are for.
- **Per-agent rules.** An agent can carry its own `always_keep` and
  `never_include` lists on top of the workflow's shared policy.

See `examples/multiagent.py`.

## Quickstart

You need Python 3.10 or newer. Nothing else. No keys, no services.

```
pip install -r requirements.txt
python3 tests/unit.py
python3 examples/quickstart.py
```

The test suite runs the whole engine in memory. The quickstart shows a full
run with no model: deterministic selection, a large file entering the
prompt as a ledger line plus its first page, the pages fetched back and
rejoined byte for byte against the stored SHA-256, a dropped item fetched
back mid-step, and the privacy list holding on the fetch back door.

## Where things are

```
engine/        the runtime: the per-step cycle, the fetch and recall tools,
               the multi-agent coordinator. graph.py, markov.py, cascade.py,
               ev_gate.py, policy.py and store.py implement the next-step
               prediction and rule-priming experiments measured by eval/.
compiler/      the static half: the catalog, the candidate window, the
               policy enforcement, and the paged ledger.
storage/       in-memory, Redis hot, and Postgres durable storage, plus the
               schema file and the retention tool.
model/         the selector client: the OpenAI compatible HTTP client, the
               frozen prompt contract, and the output parser.
otel/          OpenTelemetry adapters for LangGraph, CrewAI, LlamaIndex,
               AutoGen, the OpenAI Agents SDK, and custom agents.
validation/    daily measurement runs over scenario libraries.
eval/          backtests and evaluation runners.
training/      the fine-tune pipeline for the selector, plus the dataset
               used for the original fine-tune.
apps/          scenario definitions used by validation and eval.
subjects/      scripted and live agents used by the evaluation tools.
demo/          runnable end-to-end demonstrations.
examples/      the quickstart and model examples.
tests/         the test suite.
docs/          deeper guides.
```

## Testing it yourself

```
python3 tests/unit.py
```

That covers the engine, the compiler, the storage layers, the OpenTelemetry
adapters, and the multi-agent layer, including the byte-exact paging
round-trips, the privacy refusals, and the trim notices.

To measure selection quality, configure a model as shown above, then:

```
python3 -m validation.run_daily --date <today> --smoke
```

The runners under `eval/` go further, replaying recorded validation days
and running longer forward tests. Every tool prints the numbers measured by
your own run.

## Training your own selection model

The original selector was a fine-tuned Qwen3 8B trained with QLoRA (rank 16,
two epochs). `training/` holds the full pipeline: building the dataset,
training, evaluating, and exporting. The dataset used for the original
fine-tune is included, so you can train the same model yourself without
building anything first. It lives in `training/data/processed/`: 4,026 chat
examples measured by a re-runnable counter — 3,334 train, 252 validation,
359 test, 81 stress — with every source and license listed in
[training/DATASET_CARD.md](training/DATASET_CARD.md).

A small model is the sweet spot: the task is picking ids from a menu, not
writing prose. See `training/README.md` for the exact steps.

## License

MIT. See [LICENSE](LICENSE).
