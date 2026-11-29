"""Engine ports — dependency inversion boundary.

The engine core defines the interface; the `model/` package implements it.
The engine NEVER imports model/, subjects/, or apps/ (enforced by the
architecture-purity unit test). A T2 router is INJECTED into the runtime by
the composition root (eval harness / serving code).
"""
from __future__ import annotations

from abc import ABC, abstractmethod


class T2Router(ABC):
    """AI-model fallback router contract (implemented by model/backends.py).

    route(ctx) -> [(node_id, p), ...] best-first (p in (0, 1], descending),
    or None to abstain / on ANY failure (fail-safe: the deterministic tiers
    always cover the recall).

    ctx keys:
      tenant      tenant/app id
      n1, n0      previous two node ids (n1 may be None)
      shape       arg shape of n0
      outcome     outcome label of n0
      candidates  valid successor node ids (hard gate: the router must only
                  return ids from this list; the runtime filters anyway)
    """

    @abstractmethod
    def route(self, ctx: dict) -> list | None:
        """Abstract contract — implemented by model/backends.py."""
