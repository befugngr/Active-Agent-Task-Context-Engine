"""Agent context assembly — what the framework LLM physically receives.

The selector prompt (compiler.context.selector_prompt) is what the MODEL
sees. THIS module renders what the AGENT sees: the invariant header (static
preamble + auto-scoped memory blocks) plus the FETCHED PAYLOAD CONTENT of
every selected item, plus the current turn. Content, not summaries — this
is the actual context the agent reasons over, and its token count is the
JIT arm of the benchmark.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# The agent's ONLY generic advertisement of the recall tools. The string is
# byte-frozen: it is constant across benchmark arms so it cancels out of
# reduction metrics; changing it is a deliberate re-freeze, same discipline
# as the selector's FROZEN_SYSTEM_PROMPT. (The per-step list of trimmed ids
# lives in the DYNAMIC TRIM-NOTICE block appended by engine/runtime.py —
# the notice, not this preamble, carries it, so this string stays frozen.)
STATIC_PREAMBLE = (
    "You are an agent with just-in-time context. Only the items needed for "
    "the CURRENT step are included below. If you need something that is not "
    "here, call fetch_hidden_context(item_id) to recall it on demand. Large "
    "items appear as PAGED-LEDGER entries with their page count and sha256; "
    "load any exact page verbatim with fetch_pages(item_id, [page_no, ...]) "
    "— nothing was summarized or lost."
)


@dataclass
class ContextBlock:
    item_id: str
    kind: str
    name: str
    content: str
    tokens: int


@dataclass
class AgentContext:
    run_id: str
    step_number: int
    blocks: list[ContextBlock] = field(default_factory=list)
    user_message: str = ""
    last_action_outcome: str = ""
    stats: dict = field(default_factory=dict)

    @property
    def tokens(self) -> int:
        return sum(b.tokens for b in self.blocks)

    @property
    def item_ids(self) -> list[str]:
        return [b.item_id for b in self.blocks]


def render_agent_prompt(ctx: AgentContext, preamble: str = STATIC_PREAMBLE,
                        preamble_tokens: int = 64) -> str:
    """Render the final prompt: preamble + payload blocks + current turn.

    preamble_tokens is added to stats under the caller's control (the
    preamble is constant across arms, so it cancels out of reduction
    metrics; it is included in absolute token counts)."""
    parts: list[str] = [preamble]
    for b in ctx.blocks:
        parts.append(f"\n[{b.item_id}] {b.kind}: {b.name}\n{b.content}")
    parts.append(f"\nUSER REQUEST: {ctx.user_message}")
    if ctx.last_action_outcome:
        parts.append(f"PREVIOUS STEP OUTCOME: {ctx.last_action_outcome}")
    ctx.stats["prompt_tokens"] = ctx.tokens + preamble_tokens
    return "\n".join(parts)
