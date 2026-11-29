"""Recall — the two-phase clear safety net.

Context wiping is aggressive by design; when the model's selection misses an
item the step actually needs, the agent recalls it BY ID mid-step through
fetch_hidden_context(). This is the "agent can ask for it back" half of the
two-phase design, and it is what critical_recall is measured AFTER in the
benchmark contract.

Hard rule: never_include is a privacy/safety lever — recall REFUSES those
ids exactly like the compiler does. The safety net recovers misses, never
overrides.

DISCOVERY CONTRACT (2026-11-18 reversal of the silent-trim design,
changed ON PURPOSE with the pinning tests): recall still fires ONLY
when the agent asks — the engine never pushes CONTENT back. But the
engine now NAMES what it cut: every id removed from the step window
(compiler budget drops, attention page/small trims, forced trims)
appears in the capped TRIM-NOTICE block of the assembled prompt, and
the full uncapped list is demand-pull via fetch_trimmed_manifest().
The agent can therefore ask for anything the engine removed, even an
id it never saw before the trim — an agent cannot ask for something
it does not know exists, and "saved but unfindable" is lost in
practice. The cross-step repair channel is unchanged: the agent's own
output becomes last_action_outcome (capped at 240 chars) and re-ranks
the next candidate menu. Mid-step recalls count against the same
attention budget as assembly, so the live window stays bounded for the
whole step.
"""
from __future__ import annotations

from dataclasses import dataclass

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only, no runtime import
    from .runtime import JitEngine


@dataclass
class RecallResult:
    ok: bool
    item_id: str
    content: str = ""
    reason: str = ""
    tokens: int = 0


def fetch_hidden_context(engine: "JitEngine", run_id: str,
                         item_id: str) -> RecallResult:
    """Standalone form of JitEngine.fetch_hidden_context (same contract)."""
    return engine.fetch_hidden_context(run_id, item_id)
