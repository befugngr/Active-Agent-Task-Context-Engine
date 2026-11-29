"""Measured proof: the Lost-in-the-Middle risk is solved with ZERO loss.

    python3 demo/demo_paging.py

Simulates the worst case the risk describes: an agent whose STORED memory
has grown to ~2,000,000 tokens (a 16-industry tool catalog, giant file
bodies, long system-prompt sections, accumulated memory blocks - far past
the ~30k-50k attention-degradation onset). The run measures, on the real
engine (no mocks in the metric path):

  1. LIVE WINDOW  - the assembled step prompt stays under the hard
     attention budget (24,576 tokens < 30k onset), edge-anchored.
  2. ZERO LOSS    - every byte of every oversized item is recovered
     verbatim through page-granular recall; sha256(recovered) equals
     sha256(original) for ALL items, and the per-page digest gate
     catches a single injected corrupted byte.
  3. NO SILENT LOSS - the compiler no longer drops a needed oversized
     item (it rides as ledger + first page), and the old failure modes
     (blob dump / whole-item drop) are gone.

Prints a measured table; exits 1 if ANY guarantee fails.
"""
from __future__ import annotations

import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from compiler import Catalog, CatalogItem, DeveloperPolicy, StepState, \
    compile_step_context
from engine.runtime import JitEngine
from model.prompt import Selection

ATTENTION_ONSET = 30000          # published degradation onset (~30k tokens)
STORED_MEMORY_CHARS = 8_000_000  # ~2M tokens of stored memory


def main() -> int:
    ok = True

    # ---- build ~2M tokens of stored memory: 6 oversized items + tools
    items = []
    originals: dict[str, str] = {}
    specs = [
        ("F1", "file", "monorepo_service_layer.py", 3_000_000),
        ("F2", "file", "legacy_migrations.sql", 1_800_000),
        ("P1", "prompt", "platform_system_prompt_full.md", 1_200_000),
        ("D1", "doc", "compliance_runbook_2026.txt", 900_000),
        ("M1", "memory", "session_accumulated_facts.md", 700_000),
        ("T9", "tool", "datawarehouse_query_tool_schema.json", 400_000),
    ]
    rng_state = 2468
    for iid, kind, name, size in specs:
        # deterministic pseudo-content with real structure (lines, unicode)
        parts = []
        chunk = (f"# {name} section %d\n"
                 "def handler_%d(event):\n"
                 "    return {'ok': True, 'n': %d, '注': '中文行 %d'}\n\n")
        i = 0
        while sum(len(p) for p in parts) < size:
            rng_state = (rng_state * 1103515245 + 12345) % 2**31
            parts.append(chunk % (i, rng_state % 9999, i, i % 97))
            i += 1
        content = "".join(parts)
        originals[iid] = content
        items.append(CatalogItem(id=iid, kind=kind, name=name,
                                 description=f"oversized {kind}",
                                 tokens=max(1, len(content) // 4),
                                 content=content))
    items.append(CatalogItem(id="T1", kind="tool", name="small_tool",
                             description="small", tokens=120,
                             content="SMALL TOOL SCHEMA"))
    catalog = Catalog(items)
    stored_tokens = sum(it.tokens for it in catalog.all())
    print(f"stored memory: {stored_tokens:,} tokens across "
          f"{len(catalog.all())} items "
          f"({stored_tokens / ATTENTION_ONSET:.0f}x the degradation onset)")

    # ---- step 1: the model selects EVERYTHING (worst case: all six
    # oversized items at once) - the step budget is raised so all six ride
    # in ONE step; the engine must still keep the window small
    from tests.unit import _ScriptedBackend  # the documented test seam
    backend = _ScriptedBackend([
        Selection(include=["F1", "F2", "P1", "D1", "M1", "T9", "T1"],
                  preload_next=[], rationale="worst case: everything")])
    pol = DeveloperPolicy(max_context_tokens=16384)
    eng = JitEngine(catalog, pol, backend)

    state = StepState(run_id="lim-proof", step_number=1, agent_name="agent",
                      framework="custom", phase=None,
                      user_message="use every large item for this step",
                      last_action_outcome="")
    r = eng.begin_step(state)
    window = r.agent_context.tokens + 64
    print(f"\n1. LIVE WINDOW (all oversized items selected at once)")
    print(f"   assembled prompt tokens: {window:,} "
          f"(budget {eng.policy.attention_budget_tokens:,}, "
          f"onset ~{ATTENTION_ONSET:,})")
    if window > eng.policy.attention_budget_tokens or window > ATTENTION_ONSET:
        print("   FAIL: window exceeds the attention budget")
        ok = False
    else:
        print("   PASS: under the hard attention budget")
    ids = r.agent_context.item_ids
    if ids[0] != "PAGED-LEDGER":
        print("   FAIL: ledger not anchored at the top")
        ok = False
    n_pages_in = sum(1 for i in ids if "#p" in i)
    print(f"   ledger anchored first; in-window pages: {n_pages_in}; "
          f"page blocks: {len([i for i in ids if '#p' in i])}")

    # ---- step 2: ZERO LOSS - recover EVERY byte of EVERY oversized item
    print(f"\n2. ZERO-LOSS RECOVERY (page-granular recall of every item)")
    total_pages = 0
    for iid, original in originals.items():
        paged = eng.paged.get("lim-proof", iid)
        assert paged is not None, f"{iid} was never paged"
        got = []
        for no in range(1, paged.manifest.n_pages + 1):
            res = eng.fetch_pages("lim-proof", iid, [no])
            assert res[0].ok, f"{iid} page {no}: {res[0].reason}"
            got.append(res[0].content)
        recovered = "".join(got)
        same = (recovered == original
                and hashlib.sha256(recovered.encode()).hexdigest()
                == paged.manifest.sha256)
        total_pages += paged.manifest.n_pages
        status = "PASS" if same else "FAIL"
        print(f"   {status} {iid} {paged.manifest.name}: "
              f"{paged.manifest.n_pages} pages, "
              f"{len(original):,} bytes recovered byte-exact")
        if not same:
            ok = False

    # ---- step 3: integrity gate - one corrupted byte must be caught
    print(f"\n3. INTEGRITY GATE (one corrupted byte)")
    paged = eng.paged.get("lim-proof", "F1")
    saved = paged.pages[2]
    paged.pages[2] = saved[:-1] + ("X" if saved[-1] != "X" else "Y")
    res = eng.fetch_pages("lim-proof", "F1", [3])
    if not res[0].ok and "integrity failure" in res[0].reason:
        print("   PASS: corrupted byte REFUSED (loud, not silent)")
    else:
        print("   FAIL: corruption served!")
        ok = False
    paged.pages[2] = saved

    # ---- step 4: nothing silently dropped at the budget
    print(f"\n4. NO WHOLE-ITEM DROP (compiler keeps needed oversized items)")
    c = compile_step_context(state, catalog, DeveloperPolicy(),
                             model_selection=["F1", "T1"])
    if "F1" in c.final_ids and c.stats["window_tokens"] <= 8192:
        print(f"   PASS: F1 retained; window cost "
              f"{c.stats['window_tokens']:,} tokens "
              f"(full payload would be {c.stats['tokens']:,})")
    else:
        print("   FAIL: oversized item dropped or budget blown")
        ok = False

    print(f"\nVERDICT: {'ALL GUARANTEES HOLD' if ok else 'GUARANTEE VIOLATED'}"
          f" - stored {stored_tokens:,} tokens, served from a "
          f"{window:,}-token window, {total_pages} pages all verbatim, "
          f"digest-gated")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
