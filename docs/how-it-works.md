# How it works

This guide walks through the engine in detail. Everything here matches what
the code in `engine/` actually does. If you just want to run something, start
with the README and `examples/quickstart.py`.

## The pieces

- **Catalog** (`compiler/`). All your items. An item is text with an id, a
  type (tool, file, prompt, doc, or memory), a name, a one line description,
  and the full content. Items never change once stored.
- **Policy** (`compiler/policy.py`). Your rules. Memory blocks (persona,
  shared notes), items that must always be included, items that must never be
  included, and phase rules (an item only during certain phases of work).
- **Store** (`storage/`). Holds the content. In memory by default, Redis as a
  hot cache, Postgres with pgvector as durable storage.
- **Engine** (`engine/runtime.py`). Runs the per step cycle described below.
- **Selection model** (`model/`). Reads the menu and returns ids. Optional.
- **Adapters** (`otel/`). Turn framework events into the one event format the
  engine understands.

## One step, in detail

Your agent is running along, doing its work. The engine watches the
OpenTelemetry event stream. When a step boundary arrives (a new user message,
the next node in a graph, the next turn of a conversation), the engine builds
the context for that step:

1. **Wipe.** The step context is rebuilt from zero every step. Nothing leaks
   in from the previous step unless it is picked again. This keeps behavior
   predictable and testable.
2. **Check the warm guess.** The previous step's model call may have guessed
   what this step would need. If that guess exists and nothing has changed
   (no error happened, the user did not switch topics, the step number
   matches, the guess has not gone stale), it is used with no model call at
   all. This is the biggest latency saver.
3. **Selection.** If there is no warm guess, the model is asked: here is the
   menu, here is what the agent is doing, which ids do we need this step, and
   which will the next step need? The model only ever sees the menu (ids and
   one line descriptions), never full content. With no model attached, the
   keyword picker does this by matching the step text against item
   descriptions.
4. **Enforcement.** Your policy is applied on top of whatever was picked.
   Never include items are removed no matter who asked for them. Always
   include items are added no matter who forgot them. Phase rules apply. The
   model does not get the final word on anything.
5. **Fetch.** The picked items are read from the store in full text. Each one
   is checked against its stored SHA-256 hash. Items larger than one page
   (2048 tokens by default) become a table of contents entry plus their first
   page. The full item is never truncated or summarized.
6. **Assembly.** The prompt pieces go together in a fixed order: a short
   header, the list of big item entries, the pages, the small items, a drop
   notice if anything was cut, and the current user turn. The header and the
   big item entries sit at the top because models read the edges of a prompt
   more reliably than the middle. The whole thing is capped at the budget
   (24,576 tokens by default). If it is over, the engine drops pages first,
   then whole small items, least relevant first, and names every dropped id in
   the drop notice. Bytes are never edited to make things fit.
7. **Warm up the next step.** The ids the model guessed for the next step are
   stored. They came free with the same response, so this costs nothing.
8. **Fetch back during the step.** At any point mid-step, the agent can ask
   for an item it is missing. The engine returns the exact stored text and
   charges it against the same budget, making room by dropping pages if
   needed. A never include item is refused, always. The engine also supports
   fetching specific pages of a big item, searching the visible menu with a
   new query, and listing everything that was dropped.

## Why the menu and not the documents

The model call that picks context is deliberately tiny. Menus of ids and one
line descriptions keep the call small, fast, and cheap, which means a local or
small model can usually do the job. It also means the picker can be swapped
without touching anything else, because its whole world is the menu.

## What is deterministic and what is not

The model picks context. Everything else is deterministic code:

- Storing, hashing, and fetching content
- Policy enforcement and the budget
- The drop notice and the fetch back tools
- Multi-agent isolation and handoffs
- The keyword picker fallback

This split is why the engine keeps running when the model is slow, rate
limited, or absent. The model improves what gets selected. The machinery
around it does not depend on the model being there.

## Multi-agent

`engine/multiagent.py` provides a coordinator that runs many agents on one
engine:

- Every agent gets its own run with its own context, warm guesses, and
  history. One agent cannot bleed into another's context.
- **Handoffs.** An agent can pass a note to another agent. The note is stored
  as a full item in the receiving agent's catalog, so it can be read in exact
  text at any point. An error note also forces the receiving agent to stop
  trusting warm guesses for one step, since the situation changed.
- **Shared memory blocks.** Blocks shared by the whole crew. Update one and
  every agent sees the new content on its next step.
- **Peer summaries.** Each agent can see one line summaries of what the
  others are for.
- **Per agent rules.** An agent can have its own always include or never
  include lists on top of the workflow's shared policy.

## Seeing it yourself

- `examples/quickstart.py` runs a small catalog through three steps with no
  model, loads pages of a big item, and fetches back a dropped item.
- `demo/demo_paging.py` loads a very large store and shows the prompt staying
  small while every page stays exactly reachable.
- `demo/run_demo.py` runs the full cycle with a live model, warm guesses
  included. Set `JIT_MODEL_URL` first.
- `python3 tests/unit.py` exercises all of the above in code.
