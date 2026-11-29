"""Shared engine types — the runtime input contract.

`Step` is the ONLY type a caller must produce to drive the JIT runtime. In
production it is synthesized from the real agent's observed behavior (tool
calls, declared stickiness, asset references). Every field is OPTIONAL from
the engine's point of view (safe defaults below) — the engine never requires
developer declarations to function:

  sticky_decls  agent-runtime declarations (defaults to none)
  writes        entity version bumps (defaults to none)
  atomic        whether the step can demand-fetch mid-step (defaults False =
                pure demand paging; atomicity is a DECLARED property, never
                assumed)

`required` is ground truth used ONLY for accounting/evaluation (missing,
rollback, precision). The engine's own decisions never read it.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Step:
    node: str
    arg_shape: str = "none"
    outcome: str = "ok"
    required: set = field(default_factory=set)   # ground truth (eval only)
    sticky_decls: list = field(default_factory=list)  # [(asset, ttl)]
    writes: list = field(default_factory=list)   # [(entity, content)]
    tool_ms: float = 0.0                         # step's own execution window
    atomic: bool = False                         # declared, never assumed
