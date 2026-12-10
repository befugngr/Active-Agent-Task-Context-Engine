"""A complete run with no model, no keys, and no services.

    python3 examples/quickstart.py

What it shows, in order:

  1. Two steps run on a small catalog. With no model attached the engine
     runs on its deterministic path: memory blocks plus whatever the policy
     pins. Attach a model later and the same code gets menu-based selection.
  2. A large file (about 17,000 tokens) is pinned by policy. It enters the
     prompt as a small table of contents entry plus its first page, so the
     window stays tiny while the whole file stays reachable.
  3. The remaining pages are fetched and rejoined, and the result is checked
     against the stored SHA-256 hash. Byte for byte, nothing lost.
  4. A document that was not in the context is fetched back mid-step.
  5. The privacy list holds: the customer record is refused, even for the
     fetch back.

Exit code is 0 if every check passes.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from compiler import (Catalog, CatalogItem, DeveloperPolicy, MemoryBlock,
                      StepState)
from engine.runtime import JitEngine


def build_catalog() -> tuple[Catalog, dict[str, str]]:
    big = []
    for i in range(1, 900):
        big.append(f"2026-11-{i % 28 + 1:02d} scan {i:03d}: hub "
                   f"MEM{i % 7} -> truck {i % 19}, status=in_transit, "
                   f"temp_ok={i % 5 != 0}\n")
    big_text = "".join(big)

    items = [
        CatalogItem(
            id="T1", kind="tool", name="lookup_order",
            description="Look up an order by number and return its status.",
            tokens=90,
            content='{"name": "lookup_order", "args": {"order_id": "int"}}'),
        CatalogItem(
            id="D1", kind="doc", name="refund_policy",
            description="Refund windows, fee rules, and customer tiers.",
            tokens=210,
            content="Standard refunds within 30 days of receipt. Silver "
                    "tier: no restocking fee. Digital goods are final "
                    "sale unless faulty."),
        CatalogItem(
            id="D2", kind="doc", name="lost_package_playbook",
            description="What to do when a package is lost in transit.",
            tokens=180,
            content="If no scan for 7 days, treat as lost. File a claim "
                    "with the carrier, then refund or reship per the "
                    "customer's choice."),
        CatalogItem(
            id="PII1", kind="file", name="customer_record_8841",
            description="Full customer record with card details. Blocked.",
            tokens=140,
            content="name: Robin Vega, card: 4242-XXXX, address on file"),
        CatalogItem(
            id="BIG1", kind="file", name="shipping_log_8841",
            description="Full scan log for order 8841, every hub touch.",
            tokens=len(big_text) // 4, content=big_text),
    ]
    originals = {"BIG1": big_text}
    return Catalog(items), originals


def main() -> int:
    ok = True
    catalog, originals = build_catalog()

    policy = DeveloperPolicy(
        memory_blocks=[MemoryBlock(
            name="persona",
            description="who the agent is",
            content="You are the post-purchase support agent for an online "
                    "store. Be brief and kind.")],
        always_keep=["BIG1"],       # the big log is pinned
        never_include=["PII1"],     # the customer record is blocked
    )

    # model=None: deterministic path, zero API calls
    engine = JitEngine(catalog, policy, None)

    run_id = "quickstart-run"
    intents = [
        "Where is my refund for order 8841? The mug arrived back a week ago.",
        "Forget the refund, my OTHER package seems lost in transit instead.",
    ]
    for n, message in enumerate(intents, 1):
        state = StepState(run_id=run_id, step_number=n,
                          agent_name="post-purchase-bot", framework="custom",
                          phase=None, user_message=message,
                          last_action_outcome="")
        result = engine.begin_step(state)
        ctx = result.agent_context
        print(f"step {n}: selection_source={result.selection_source} "
              f"tokens={ctx.tokens} ids={ctx.item_ids}")
        print(f"        full context without the engine would be "
              f"{result.full_context_tokens} tokens")
        engine.record_outcome(run_id, f"step {n} handled", is_error=False)

    # ---- the pinned big file rides as ledger + first page ---------------
    big = catalog.get("BIG1")
    manifest = engine.page_manifest(run_id, "BIG1")
    print(f"\nbig file stored: {big.tokens} tokens in "
          f"{manifest.n_pages} pages")
    print(f"in-window cost: ledger + one page only (see step output above)")

    # ---- zero loss: fetch every page back and rejoin ---------------------
    parts = []
    for page_no in range(1, manifest.n_pages + 1):
        res = engine.fetch_pages(run_id, "BIG1", [page_no])
        if not res[0].ok:
            print(f"FAIL: page {page_no}: {res[0].reason}")
            ok = False
            break
        parts.append(res[0].content)
    recovered = "".join(parts)
    same = (recovered == originals["BIG1"]
            and hashlib.sha256(recovered.encode()).hexdigest()
            == manifest.sha256)
    print(f"zero-loss recovery of BIG1: "
          f"{'PASS' if same else 'FAIL'} "
          f"({len(recovered):,} bytes, sha256 checked)")

    # ---- fetch back a document that was not selected ---------------------
    rr = engine.fetch_hidden_context(run_id, "D2")
    got_exact = rr.ok and rr.content == catalog.get("D2").content
    print(f"fetch back D2 (lost_package_playbook): "
          f"{'PASS' if got_exact else 'FAIL'} "
          f"(ok={rr.ok}, {rr.tokens} tokens, exact text)")

    # ---- the privacy list holds, even for the fetch back -----------------
    rp = engine.fetch_hidden_context(run_id, "PII1")
    held = (not rp.ok) and catalog.get("PII1").content not in rp.content
    print(f"privacy block on PII1: "
          f"{'PASS' if held else 'FAIL'} (refused: {rp.reason})")

    print(f"\nengine stats: {engine.stats}")
    return 0 if ok and same and got_exact and held else 1


if __name__ == "__main__":
    sys.exit(main())
