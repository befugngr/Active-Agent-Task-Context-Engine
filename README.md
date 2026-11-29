# JIT Context Engine

A context and memory system for AI agents. Your agent sees a short menu of
everything you have stored, and pulls the exact text of an item only when it
needs it.

JIT stands for just in time. Context arrives when the agent needs it, instead
of everything being loaded into the prompt up front.

You can run it with no AI model at all, with any OpenAI compatible model, or
with your own fine-tuned model. The original build used a fine-tuned Qwen3 8B.

## The problem it solves

Most agent projects hit the same wall. You give the agent your documents,
tool descriptions, prompts, and past notes, and the prompt grows until one
of three things happens:

1. You run out of window space, so you start cutting things out.
2. You summarize to save space, and the summary quietly loses the one detail
   that mattered.
3. You use search (RAG) to pick a few chunks, and the agent sometimes gets a
   similar looking chunk instead of the right one.

All three have the same flaw. The agent no longer has access to the exact
original text when it turns out to need it.

## How it works

ne step, in detail
Your agent is running along, doing its work. The engine watches the OpenTelemetry event stream. When a step boundary arrives (a new user message, the next node in a graph, the next turn of a conversation), the engine builds the context for that step:

Wipe. The step context is rebuilt from zero every step. Nothing leaks in from the previous step unless it is picked again. This keeps behavior predictable and testable.
Check the warm guess. The previous step's model call may have guessed what this step would need. If that guess exists and nothing has changed (no error happened, the user did not switch topics, the step number matches, the guess has not gone stale), it is used with no model call at all. This is the biggest latency saver.
Selection. If there is no warm guess, the model is asked: here is the menu, here is what the agent is doing, which ids do we need this step, and which will the next step need? The model only ever sees the menu (ids and one line descriptions), never full content. With no model attached, the keyword picker does this by matching the step text against item descriptions.
Enforcement. Your policy is applied on top of whatever was picked. Never include items are removed no matter who asked for them. Always include items are added no matter who forgot them. Phase rules apply. The model does not get the final word on anything.
Fetch. The picked items are read from the store in full text. Each one is checked against its stored SHA-256 hash. Items larger than one page (2048 tokens by default) become a table of contents entry plus their first page. The full item is never truncated or summarized.
Assembly. The prompt pieces go together in a fixed order: a short header, the list of big item entries, the pages, the small items, a drop notice if anything was cut, and the current user turn. The header and the big item entries sit at the top because models read the edges of a prompt more reliably than the middle. The whole thing is capped at the budget (24,576 tokens by default). If it is over, the engine drops pages first, then whole small items, least relevant first, and names every dropped id in the drop notice. Bytes are never edited to make things fit.
Warm up the next step. The ids the model guessed for the next step are stored. They came free with the same response, so this costs nothing.
Fetch back during the step. At any point mid-step, the agent can ask for an item it is missing. The engine returns the exact stored text and charges it against the same budget, making room by dropping pages if needed. A never include item is refused, always. The engine also supports fetching specific pages of a big item, searching the visible menu with a new query, and listing everything that was dropped.

The result is a prompt that stays small and an agent that can still reach
everything. Like a person working next to a filing cabinet with a good index,
instead of a person carrying a briefcase of photocopies.

## The rules it never breaks

- **No summaries, ever.** Content is served exactly as stored, or pointed to.
  Pages of a big item always rejoin into the original text, byte for byte.
- **Checksums on everything.** Each item gets a SHA-256 hash when stored, and
  every fetch is checked against it. Each page of a big item is checked too.
- **Nothing disappears silently.** If the budget forces the engine to drop
  something, the prompt names exactly what was dropped, and the agent can
  fetch it back.
- **Big documents stay whole.** Anything larger than one page (2048 tokens by
  default) enters the prompt as a small table of contents entry plus its
  first page. The rest loads page by page on request, exact bytes.
- **A privacy list.** Items you mark as never include cannot enter the
  prompt, not even through the fetch back door.
- **No hard dependency on a model.** With no model it runs on the keyword
  picker. If a model call fails or returns garbage, that step falls back to
  the keyword picker and the agent keeps running.
- **A hard cap per step.** The assembled prompt stays under a budget you set
  (24,576 tokens by default).

## Quickstart

You need Python 3.10 or newer. Nothing else. No keys, no services.

```
pip install -r requirements.txt
python3 tests/unit.py
python3 examples/quickstart.py
```

The test suite runs the whole engine in memory. The quickstart example shows
a full run: selection without a model, paged loading of a big document, and a
fetch back of a dropped item.

## Attaching a model

Three ways to run, all with the same code. You set environment variables and
the engine picks the mode by itself.

**1. No model.** Set nothing. The keyword picker selects context. Fully
deterministic, zero calls, zero keys.

**2. Any OpenAI compatible endpoint.** This covers vLLM, Ollama, LM Studio,
llama.cpp, and most hosted APIs.

```
export JIT_MODEL_URL=http://localhost:11434/v1
export JIT_MODEL_NAME=qwen3:8b
python3 examples/with_custom_model.py
```

Set `JIT_MODEL_KEY` too if your endpoint needs a key.

**3. Your own fine-tuned model.** The original build used a fine-tuned
Qwen3 8B, trained with QLoRA to read the menu and return ids. Point
`JIT_MODEL_URL` at it once it is served. The training code is included in
`training/`.

What the model actually does: read the menu (ids plus one line descriptions)
and return a short JSON list of ids for this step, plus a guess for the next
step. It never reads full documents, so the call stays small and cheap, and a
local model is usually good enough. Full setup recipes are in
[docs/connect-a-model.md](docs/connect-a-model.md).

## Plugging in your agent

The engine is driven by OpenTelemetry spans. Point your trace pipeline at it
and it starts working.

```python
from opentelemetry.sdk.trace import TracerProvider
from otel import JITSpanProcessor

provider = TracerProvider()
provider.add_span_processor(JITSpanProcessor(engine.ingest_event))
```

Adapters for the common frameworks are in `otel/mappings/`. If your framework
has no tracing, `otel/mappings/custom.py` shows how to emit the needed spans
yourself in about twenty lines.

## Storage

Three modes, chosen by environment variables, same code in all cases:

- Set nothing: everything runs in memory. Fine for one process and small or
  medium data.
- `JIT_REDIS_URL`: Redis as a hot cache.
- `JIT_PG_DSN`: Postgres with pgvector as durable storage.

```
docker compose up -d
export JIT_REDIS_URL=redis://localhost:6379/0
export JIT_PG_DSN=postgresql://jit:jit@localhost:5432/jit
```

The compose file starts Redis and Postgres with the schema already applied.
Details and a data retention tool are covered in
[docs/self-hosting.md](docs/self-hosting.md).

## Multi-agent

One engine can serve a whole crew. Each agent gets its own isolated context,
agents can hand work to each other with notes the receiving agent can read in
full, and memory blocks can be shared across agents. See
`examples/multiagent.py`.

## Where things are

```
engine/        the runtime. The per step cycle, the fetch and recall tools,
               and the multi-agent coordinator.
compiler/      builds the menu, enforces your policy, and assembles the
               prompt under the budget.
storage/       in-memory, Redis, and Postgres storage. Plus the schema file
               and the retention tool.
model/         talks to your selection model. OpenAI compatible HTTP client,
               the prompt the model sees, and the output parser.
otel/          OpenTelemetry adapters for LangGraph, CrewAI, LlamaIndex,
               AutoGen, the OpenAI Agents SDK, and custom agents.
validation/    daily measurement runs over scenario libraries.
eval/          backtests and evaluation runners.
training/      the fine-tune pipeline for the selection model, plus the
               dataset used for the original fine-tune.
apps/          scenario definitions used by validation and eval.
subjects/      scripted and live agents used by the evaluation tools.
demo/          runnable end to end demonstrations.
examples/      the quickstart and model examples.
tests/         the test suite.
docs/          deeper guides.
```

## Testing it yourself

```
python3 tests/unit.py
```

That covers the engine, the compiler, the storage layers, the OpenTelemetry
adapters, and the multi-agent layer.

To measure selection quality, configure your model as shown above, then:

```
python3 -m validation.run_daily --date <today> --smoke
```

The runners under `eval/` go further, replaying recorded validation days
and running longer forward tests. Every tool prints the numbers measured by
your own run.

## Training your own selection model

The original selector was a fine-tuned Qwen3 8B trained with QLoRA.
`training/` holds the full pipeline: building the dataset, training,
evaluating, and exporting. The dataset used for the original fine-tune is
included, so you can train the same model yourself without building anything
first. It lives in `training/data/processed/` as 4,583 chat examples split
into train, validation, test, and stress files, with every source and
license listed in `training/DATASET_CARD.md`.

A small model is the sweet spot, since the task is picking ids from a menu,
not writing prose. See `training/README.md` for the exact steps.

## License

MIT. See [LICENSE](LICENSE).
