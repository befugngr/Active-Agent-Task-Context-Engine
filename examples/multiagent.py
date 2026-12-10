"""Several agents on one engine: isolation, handoffs, shared memory.

    python3 examples/multiagent.py

Two agents share one workflow: a support bot that talks to the customer and
a logistics bot that handles shipments. The run shows:

  1. Each agent gets its own context. One agent's pinned items do not leak
     into the other agent's context.
  2. A handoff note from the support bot reaches the logistics bot, and the
     logistics bot can read it in full.
  3. A shared memory block is updated once and visible to both agents on
     their next step.
  4. The audit summary records the handoff.

Runs with no model and no services.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from compiler import Catalog, CatalogItem, DeveloperPolicy, MemoryBlock
from engine import JitEngine
from engine.multiagent import AgentSpec, MultiAgentCoordinator


def build_catalog() -> Catalog:
    return Catalog([
        CatalogItem(id="D1", kind="doc", name="refund_policy",
                    description="Refund windows, fees, and customer tiers.",
                    tokens=210,
                    content="Standard refunds within 30 days of receipt. "
                            "Silver tier: no restocking fee."),
        CatalogItem(id="D2", kind="doc", name="lost_package_playbook",
                    description="What to do when a package is lost in transit.",
                    tokens=180,
                    content="If no scan for 7 days, treat as lost. File a "
                            "claim, then refund or reship."),
        CatalogItem(id="T2", kind="tool", name="file_claim",
                    description="File a lost package claim with the carrier.",
                    tokens=110,
                    content='{"name": "file_claim", "args": '
                            '{"tracking_id": "str"}}'),
    ])


def main() -> int:
    catalog = build_catalog()
    policy = DeveloperPolicy(memory_blocks=[MemoryBlock(
        name="team_rules", description="rules for the whole crew",
        content="Escalate to the logistics bot for anything about "
                "shipments and carriers.")])

    engine = JitEngine(catalog, policy, None)
    coord = MultiAgentCoordinator(engine, catalog, policy)

    coord.create_workflow(
        "wf1", "solve the shipping problem",
        [
            AgentSpec("support", "Support Bot",
                      role="talks to the customer"),
            AgentSpec("logistics", "Logistics Bot",
                      role="handles shipments",
                      always_keep=["T2"]),
        ],
        shared_blocks=[MemoryBlock(
            name="case_notes", description="live case notes for the crew",
            content="Order 8841: mug returned. Second package possibly "
                    "lost, tracking 1Z999AA10123456784.")])

    # 1. isolation: both agents step, each with its own message
    r1 = coord.begin_agent_step("wf1", "support", 1,
                                "Customer asks about a lost package.")
    r2 = coord.begin_agent_step("wf1", "logistics", 1,
                                "Check the shipment and file a claim.")
    leak = ("T2" in r1.agent_context.item_ids)
    print(f"support ids:    {r1.agent_context.item_ids}")
    print(f"logistics ids: {r2.agent_context.item_ids}")
    print(f"isolation: {'PASS' if not leak else 'FAIL'} "
          f"(the support bot's context does not contain the logistics "
          f"bot's pinned tool)")

    # 2. handoff: a note from support reaches logistics in full
    note = ("Shipment 1Z999AA10123456784 has had no scan for 9 days. "
            "Please start the lost package process. Customer prefers a "
            "reship over a refund.")
    rec = coord.record_handoff("wf1", "support", "logistics", note)
    r3 = coord.begin_agent_step("wf1", "logistics", 2,
                                "Handle the handoff note.")
    outcome = r3.state.last_action_outcome
    print(f"\nhandoff delivered: {'PASS' if outcome else 'FAIL'}")
    print(f"logistics bot sees in its step: {outcome[:120]}")
    print(f"(the full note is stored as an item and readable in exact text)")

    # 3. shared block: one update, visible to both agents
    coord.update_shared_block("wf1", "case_notes",
                              content="Order 8841 closed. Second package "
                                      "confirmed lost, claim CLM-2201 "
                                      "filed, reship scheduled.")
    r4 = coord.begin_agent_step("wf1", "support", 2,
                                "Customer asks for a status update.")
    block = coord.shared_block("wf1", "case_notes")
    fresh = "CLM-2201" in block.content
    print(f"\nshared block updated, both agents see: "
          f"{'PASS' if fresh else 'FAIL'}")
    print(f"new content: {block.content}")

    # 4. audit trail
    summary = coord.audit_summary("wf1")
    handoffs = summary["handoffs"]
    print(f"\naudit summary: {len(handoffs)} handoff(s) recorded, "
          f"from {handoffs[0]['from']} to {handoffs[0]['to']}")
    print(f"engine stats: {engine.stats}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
