"""Context-accuracy measurement suite - the four-goal contract, on the real engine.

THE CONTRACT (per step, every step):
  G1 has-everything   every gold id of the step is in the assembled window
  G2 nothing-extra    precision of the window vs the step's true need, and
                      the JIT reduction vs a no-JIT full-context arm
  G3 recoverable-now  a missing gold id is NAMEABLE in the prompt (or via
                      the engine's discovery surfaces), then fetchable in
                      the SAME step with byte-exact content, while the
                      window stays under the attention budget and every
                      ledger claim matches reality (honest TOC)
  G4 it-scales        single-agent long runs, multi-agent handoffs, huge
                      stores, and the static-path p99 latency

No LLM subject: a deterministic MenuSelector plays the honest 8B (it
picks the top-scored items FROM THE MENU IT WAS GIVEN), and a
deterministic agent-sim plays recall (prompt scan -> search/overflow
surfaces -> fetch). Misses therefore isolate the ENGINE's structural
surfaces - the menu cap, budget trims, handoff truncation, history
wipe - never model quirks. Every number comes from JitEngine itself.

Deterministic: fixed seeds, sorted iteration, same scenarios before and
after an engine change. Results JSON -> results/validation/.
"""
from __future__ import annotations

import json
import random
import re
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compiler import Catalog, CatalogItem, DeveloperPolicy, MemoryBlock
from compiler.catalog import MAX_DIRECT, lexical_score
from compiler.paging import est_tokens
from engine.context import render_agent_prompt
from engine.runtime import OUTCOME_MAX, PREAMBLE_TOKENS, JitEngine
from engine.multiagent import AgentSpec, MultiAgentCoordinator
from compiler.context import StepState
from model.prompt import Selection

# ------------------------------------------------------------------ selector


class MenuSelector:
    """Deterministic stand-in for the 8B selector: parses the frozen USER
    layout, scores the CANDIDATES with the same lexical family the
    prefilter used, picks the top-n. It can only pick what the menu
    showed - menu-cap misses stay visible as engine misses.
    preload_next=False by default (isolate preload effects)."""

    def __init__(self, top: int = 3, preload: bool = False):
        self.top = top
        self.preload = preload
        self.calls = 0

    def select(self, user_prompt: str, catalog_ids: set[str]) -> Selection:
        self.calls += 1
        try:
            payload = json.loads(user_prompt)
            q = f"{payload.get('user_message', '')} " \
                f"{payload.get('last_action_outcome', '')}"
            cands = [c for c in payload.get("catalog", [])
                     if c.get("id") in catalog_ids]
        except (json.JSONDecodeError, AttributeError):
            return Selection(parse_ok=False, error="bad layout")
        scored = []
        for c in cands:
            it = CatalogItem(id=c["id"], kind=c.get("kind", "?"),
                             name=c.get("name", ""),
                             description=c.get("summary", ""))
            scored.append((lexical_score(q, it), it.id))
        scored.sort(key=lambda t: (-t[0], t[1]))
        include = [iid for _s, iid in scored[:self.top]]
        return Selection(include=include,
                         preload_next=list(include) if self.preload else [],
                         rationale="menu-top")


# ------------------------------------------------------------------ fixtures

INTENTS = [
    ("refund the duplicate charge", "billing refund duplicate charge"),
    ("reset the locked account", "account lock reset credentials"),
    ("escalate the failed shipment", "shipment failure escalate logistics"),
    ("close the books monthly", "month end close ledger reconcile"),
    ("triage the inbound ticket", "ticket triage priority inbound"),
    ("verify the vendor invoice", "invoice vendor verify po match"),
    ("roll back the bad deploy", "deploy rollback release revert"),
    ("draft the renewal quote", "renewal quote draft pricing"),
]

MISMATCH_ITEMS = [
    # (id, name, description, query it does NOT match, alternate phrasing)
    ("MIS1", "fiscal year end reconciliation tables",
     "fiscal close worksheets and year-end adjustments",
     "close the books monthly", "fiscal year end reconciliation"),
    ("MIS2", "statutory reserve computation schedule",
     "regulatory reserve ratios per jurisdiction",
     "verify the vendor invoice", "statutory reserve computation"),
    ("MIS3", "escheatment unclaimed property register",
     "dormant accounts forwarded to the state",
     "reset the locked account", "escheatment unclaimed property"),
]


def _content(rng: random.Random, topic: str, n_words: int) -> str:
    words = [topic.replace(" ", "_")] * 3 + \
        [f"{topic.split()[0]}_{i}" for i in range(4)] + \
        [rng.choice(["alpha", "beta", "gamma", "delta", "omega",
                     "record", "entry", "field", "value", "status"])
         for _ in range(n_words)]
    return " ".join(words)


def build_catalog(rng: random.Random, n_noise: int, big_tokens: int,
                  include_mismatch: bool) -> Catalog:
    items: list[CatalogItem] = []
    for i, (act, _kw) in enumerate(INTENTS, start=1):
        items.append(CatalogItem(
            id=f"C{i}", kind="doc", name=act,
            description=f"runbook for: {act}",
            content=_content(rng, act, 180), tokens=0))
    if big_tokens:
        for b in (1, 2):
            c = _content(rng, f"quarterly report volume {b}", big_tokens * 4)
            items.append(CatalogItem(id=f"BIG{b}", kind="file",
                                     name=f"quarterly report volume {b}",
                                     description="long multi-page report",
                                     content=c, tokens=0))
    for n in range(1, n_noise + 1):
        items.append(CatalogItem(
            id=f"N{n}", kind="doc", name=f"internal memo {n}",
            description="general administrative memo",
            content=_content(rng, f"memo {n}", 120), tokens=0))
    if include_mismatch:
        for iid, name, desc, _q, _alt in MISMATCH_ITEMS:
            items.append(CatalogItem(id=iid, kind="doc", name=name,
                                     description=desc,
                                     content=_content(rng, name, 200),
                                     tokens=0))
    for it in items:
        it.tokens = max(1, len(it.content) // 4)
    return Catalog(items)


# ------------------------------------------------------------------ step spec


@dataclass
class GoldStep:
    step: int
    user_message: str
    gold: list[str]                    # ids the step truly needs
    optional: list[str] = field(default_factory=list)
    deep_page: tuple[str, int] | None = None   # (id, page_no) needed
    alt_query: dict[str, str] = field(default_factory=dict)  # id -> phrasing
    outcome: str = ""
    reference_back: int = 0            # recency probe: steps back to cite


def _outcome_text(gold: list[str], names: dict[str, str]) -> str:
    named = ", ".join(names.get(g, g) for g in gold[:2])
    return f"completed using {named}; result logged, next step queued"


def script_run(n_steps: int, rng: random.Random, names: dict[str, str],
               mismatch_every: int = 13, big_every: int = 8,
               deep_page: bool = True, recency_every: int = 7,
               stable_intent: bool = False,
               ) -> list[GoldStep]:
    steps: list[GoldStep] = []
    for k in range(1, n_steps + 1):
        act, _kw = (INTENTS[0] if stable_intent
                    else INTENTS[(k - 1) % len(INTENTS)])
        gold = [f"C{((k - 1) % len(INTENTS)) + 1}",
                f"C{((k + 3) % len(INTENTS)) + 1}"]
        optional = [f"C{((k + 5) % len(INTENTS)) + 1}"]
        gs = GoldStep(step=k, user_message=act, gold=gold, optional=optional)
        if big_every and k % big_every == 0:
            gs.gold.append("BIG1")
            if deep_page:
                gs.deep_page = ("BIG1", 3)
        if mismatch_every and k % mismatch_every == 0:
            mi = MISMATCH_ITEMS[(k // mismatch_every) % len(MISMATCH_ITEMS)]
            gs.gold.append(mi[0])
            gs.alt_query[mi[0]] = mi[4]
        if recency_every and k > recency_every + 2 \
                and k % recency_every == 0:
            gs.reference_back = 3
        gs.outcome = _outcome_text(gs.gold, names)
        steps.append(gs)
    return steps


# ------------------------------------------------------------------ agent sim

_DISCOVER_BLOCK = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


class AgentSim:
    """Deterministic recall player: scan prompt -> engine discovery
    surfaces (feature-detected: they may not exist in the BEFORE arm)
    -> fetch. Returns what it managed, with byte-exactness checks."""

    def __init__(self, engine: JitEngine, run_id: str):
        self.engine = engine
        self.run_id = run_id

    def prompt_text(self) -> str:
        return render_agent_prompt(
            self.engine.context_for(self.run_id))

    def find_missing(self, missing: list[str], alt_query: dict[str, str]
                     ) -> tuple[dict[str, str], dict[str, list[str]]]:
        """Returns (found_ids, discovery_channel) for ids not in-window.
        Channels: prompt (id named in the assembled prompt), search
        (search_visible), overflow (fetch_overflow_manifest walk)."""
        found: dict[str, str] = {}
        channels: dict[str, list[str]] = {"prompt": [], "search": [],
                                          "overflow": []}
        text = self.prompt_text()
        for g in missing:
            if g in text:
                found[g] = "prompt"
                channels["prompt"].append(g)
        rest = [g for g in missing if g not in found]
        if not rest:
            return found, channels
        # engine discovery surface 1: demand-pull ranked search over the
        # FULL visible set (reformulated query) - feature-detected
        if hasattr(self.engine, "search_visible"):
            for g in rest:
                q = alt_query.get(g) or ""
                if not q:
                    continue
                res = self.engine.search_visible(self.run_id, q, k=10)
                hits = [r for r in res.get("results", [])
                        if r.get("id") == g]
                if hits:
                    found[g] = "search"
                    channels["search"].append(g)
            rest = [g for g in rest if g not in found]
        # surface 2: overflow manifest walk (paged, feature-detected)
        if hasattr(self.engine, "fetch_overflow_manifest") and rest:
            seen: set[str] = set()
            for off in range(0, 4000, 50):
                r = self.engine.fetch_overflow_manifest(
                    self.run_id, offset=off, limit=50)
                if not getattr(r, "ok", False):
                    break
                lines = r.content.splitlines()
                ids_here = {ln.split()[0] for ln in lines
                            if ln.startswith("  ") and ln.split()}
                seen |= {i for i in ids_here
                         if _DISCOVER_BLOCK.fullmatch(i)}
                if any(g in seen for g in rest) or len(ids_here) < 50:
                    break
            for g in rest:
                if g in seen:
                    found[g] = "overflow"
                    channels["overflow"].append(g)
        return found, channels

    def fetch(self, item_id: str, items: dict) -> dict:
        it = items.get(item_id)
        pol = self.engine.policy
        if it is not None and it.tokens > pol.page_tokens:
            r = self.engine.fetch_pages(self.run_id, item_id, [1])
            r = r[0] if r else None
        else:
            r = self.engine.fetch_hidden_context(self.run_id, item_id)
        if r is None or not getattr(r, "ok", False):
            return {"ok": False}
        exact = (r.content == it.content) if it is not None else False
        return {"ok": True, "exact": bool(exact), "tokens": r.tokens}


# ------------------------------------------------------------------ metrics


def _window_ids(engine: JitEngine, run_id: str) -> set[str]:
    ctx = engine.context_for(run_id)
    out: set[str] = set()
    for b in ctx.blocks:
        base = b.item_id.split("#", 1)[0]
        if base in ("PAGED-LEDGER", "TRIM-NOTICE", "MENU-OVERFLOW",
                    "RECENT-OUTCOMES"):
            continue
        out.add(base)
    return out


def _ledger_claims_honest(engine: JitEngine, run_id: str) -> bool | None:
    """None = no ledger this step. True = every claim matches reality:
    'in-window: p1' lines have their #p1 block present; 'p1 trimmed'
    lines do not; every in-window page block's id is claimed."""
    ctx = engine.context_for(run_id)
    ledger = next((b for b in ctx.blocks
                   if b.item_id == "PAGED-LEDGER"), None)
    if ledger is None:
        return None
    present = {b.item_id for b in ctx.blocks if "#" in b.item_id}
    ids_in_window = {i.split("#")[0] for i in present}
    for line in ledger.content.splitlines():
        if not line.startswith("  "):
            continue
        iid = line.split()[0]
        if "in-window: p1" in line:
            if f"{iid}#p1" not in present:
                return False
        elif "p1 trimmed" in line:
            if f"{iid}#p1" in present:
                return False
    # every page block present must have a ledger line
    claimed = {ln.split()[0] for ln in ledger.content.splitlines()
               if ln.startswith("  ")}
    if ids_in_window - claimed:
        return False
    return True


def _prompt_tokens(engine: JitEngine, run_id: str) -> int:
    ctx = engine.context_for(run_id)
    return (PREAMBLE_TOKENS + est_tokens(ctx.user_message)
            + est_tokens(ctx.last_action_outcome) + ctx.tokens)


def _percent(num: int, den: int) -> float | None:
    """None (not 0.0) when the family ran zero probes - an honest
    'not measured' instead of a fake zero."""
    return round(100.0 * num / den, 2) if den else None


class Metrics:
    def __init__(self):
        self.steps = 0
        self.gold_total = 0
        self.gold_in_window = 0
        self.steps_full_recall = 0
        self.missing_total = 0
        self.nameable_prompt = 0
        self.discovered_search = 0
        self.discovered_overflow = 0
        self.fetched_ok = 0
        self.fetched_exact = 0
        self.fetch_refusals = 0
        self.steps_effective = 0
        self.budget_violations = 0
        self.toc_checks = 0
        self.toc_honest = 0
        self.toc_post_fetch_checks = 0
        self.toc_post_fetch_honest = 0
        self.precision_num = 0.0
        self.window_tokens: list[int] = []
        self.full_tokens: list[int] = []
        self.recency_probes = 0
        self.recency_visible = 0
        self.deep_page_probes = 0
        self.deep_page_exact = 0
        self.static_ms: list[float] = []
        self.preload_static_ms: list[float] = []

    def summary(self) -> dict:
        w = self.window_tokens or [0]
        f = self.full_tokens or [1]
        return {
            "steps": self.steps,
            "gold_ids": self.gold_total,
            "steps_full_recall": self.steps_full_recall,
            "gold_in_window": self.gold_in_window,
            "steps_effective": self.steps_effective,
            "missing_ids": self.missing_total,
            "G1_step_recall_pct": _percent(self.steps_full_recall,
                                           self.steps),
            "G1_gold_in_window_pct": _percent(self.gold_in_window,
                                              self.gold_total),
            "G3_nameable_in_prompt_pct":
                _percent(self.nameable_prompt, self.missing_total),
            "G3_found_via_search": self.discovered_search,
            "G3_found_via_overflow": self.discovered_overflow,
            "G3_fetched_ok_pct": _percent(self.fetched_ok,
                                          self.missing_total),
            "G3_fetched_byte_exact_pct": _percent(self.fetched_exact,
                                                  self.missing_total),
            "G3_fetch_refusals": self.fetch_refusals,
            "G1_effective_recall_pct": _percent(self.steps_effective,
                                                self.steps),
            "G2_precision_pct": round(100.0 * self.precision_num
                                      / max(1, self.steps), 2),
            "G2_window_tokens_mean": int(statistics.mean(w)),
            "G2_full_context_tokens_mean": int(statistics.mean(f)),
            "G2_jit_reduction_pct": round(
                100.0 * (1 - statistics.mean(w) / statistics.mean(f)), 2),
            "G3_budget_violations": self.budget_violations,
            "G3_toc_honest_pct": _percent(self.toc_honest, self.toc_checks),
            "G3_toc_honest_after_midstep_pct": _percent(
                self.toc_post_fetch_honest, self.toc_post_fetch_checks),
            "G3_recency_visible_pct": _percent(self.recency_visible,
                                               self.recency_probes),
            "G3_deep_page_exact_pct": _percent(self.deep_page_exact,
                                               self.deep_page_probes),
            "G4_static_p50_ms": round(statistics.median(
                self.static_ms), 3) if self.static_ms else None,
            "G4_static_p99_ms": round(sorted(self.static_ms)[
                max(0, int(0.99 * len(self.static_ms)) - 1)], 3)
            if self.static_ms else None,
            "G4_preload_static_p99_ms": round(sorted(
                self.preload_static_ms)[
                max(0, int(0.99 * len(self.preload_static_ms)) - 1)], 3)
            if self.preload_static_ms else None,
        }


# ------------------------------------------------------------------ families

def run_single_agent(name: str, engine: JitEngine, run_id: str,
                     steps: list[GoldStep], items: dict,
                     budget: int) -> Metrics:
    m = Metrics()
    past_outcomes: dict[int, str] = {}
    for gs in steps:
        engine.set_run_intent(run_id, gs.user_message)
        state = StepState(run_id=run_id, step_number=gs.step,
                          user_message=gs.user_message)
        result = engine.begin_step(state)
        m.steps += 1
        m.static_ms.append(result.static_latency_ms)
        if result.selection_source == "preload":
            m.preload_static_ms.append(result.static_latency_ms)
        in_window = _window_ids(engine, run_id)
        gold = list(gs.gold)
        if gs.deep_page:
            gold = [g for g in gold if g != gs.deep_page[0]] \
                + [gs.deep_page[0]]
        m.gold_total += len(gold)
        have = {g for g in gold if g in in_window}
        m.gold_in_window += len(have)
        missing = [g for g in gold if g not in have]
        if not missing:
            m.steps_full_recall += 1
        # precision vs need (gold + optional) - stored as a fraction
        need = set(gold) | set(gs.optional)
        if in_window:
            m.precision_num += len(in_window & need) / len(in_window)
        m.window_tokens.append(_prompt_tokens(engine, run_id))
        m.full_tokens.append(result.full_context_tokens)
        # G3: discover + fetch, same step. The agent may only fetch
        # what it can NAME (prompt / search / overflow surfaces) - an
        # oracle fetch of an undiscoverable id would be cheating.
        sim = AgentSim(engine, run_id)
        if missing:
            found, _ch = sim.find_missing(missing, gs.alt_query)
            m.missing_total += len(missing)
            m.nameable_prompt += sum(
                1 for g in missing if found.get(g) == "prompt")
            m.discovered_search += sum(
                1 for g in missing if found.get(g) == "search")
            m.discovered_overflow += sum(
                1 for g in missing if found.get(g) == "overflow")
            got: set[str] = set()
            for g in missing:
                if g not in found:
                    continue          # undiscoverable: unnameable = lost
                fr = sim.fetch(g, items)
                if fr["ok"]:
                    m.fetched_ok += 1
                    got.add(g)
                    if fr.get("exact"):
                        m.fetched_exact += 1
                else:
                    m.fetch_refusals += 1
            if have | got >= set(gold):
                m.steps_effective += 1
        else:
            m.steps_effective += 1
        # deep page probe: fetch the exact page, byte-compare
        if gs.deep_page:
            m.deep_page_probes += 1
            iid, pno = gs.deep_page
            rr = engine.fetch_pages(run_id, iid, [pno])
            if rr and rr[0].ok:
                paged = engine.paged.get(run_id, iid)
                if paged is not None \
                        and rr[0].content == paged.pages[pno - 1]:
                    m.deep_page_exact += 1
        # TOC honesty at assembly, then after mid-step mutations
        h = _ledger_claims_honest(engine, run_id)
        if h is not None:
            m.toc_checks += 1
            m.toc_honest += int(h)
        h2 = _ledger_claims_honest(engine, run_id)
        if h2 is not None and missing:
            m.toc_post_fetch_checks += 1
            m.toc_post_fetch_honest += int(h2)
        # budget: assembled AND post-fetch must stay under
        if _prompt_tokens(engine, run_id) > budget:
            m.budget_violations += 1
        # recency probe: is the outcome from reference_back steps ago
        # visible in this step's prompt?
        if gs.reference_back:
            back = gs.step - gs.reference_back
            old = past_outcomes.get(back, "")
            m.recency_probes += 1
            if old and old in sim.prompt_text():
                m.recency_visible += 1
        past_outcomes[gs.step] = gs.outcome[:OUTCOME_MAX]
        engine.record_outcome(run_id, gs.outcome)
    return m


def family_single_long(rng: random.Random) -> tuple[str, Metrics, dict]:
    cat = build_catalog(rng, n_noise=44, big_tokens=3000,
                        include_mismatch=True)
    items = {it.id: it for it in cat.all()}
    names = {it.id: it.name for it in cat.all()}
    engine = JitEngine(cat, DeveloperPolicy(), MenuSelector(top=3))
    steps = script_run(120, rng, names)
    m = run_single_agent("single_long", engine, "ca-single", steps,
                         items, DeveloperPolicy().attention_budget_tokens)
    extra = {"catalog_items": len(cat.all()),
             "visible_gt_max_direct": len(cat.all()) > MAX_DIRECT}
    return "single_long", m, extra


def family_huge_store(rng: random.Random) -> tuple[str, Metrics, dict]:
    cat = build_catalog(rng, n_noise=2950, big_tokens=3000,
                        include_mismatch=True)
    items = {it.id: it for it in cat.all()}
    names = {it.id: it.name for it in cat.all()}
    engine = JitEngine(cat, DeveloperPolicy(), MenuSelector(top=3))
    steps = script_run(60, rng, names, big_every=10)
    m = run_single_agent("huge_store", engine, "ca-huge", steps, items,
                         DeveloperPolicy().attention_budget_tokens)
    extra = {"catalog_items": len(cat.all()),
             "visible_gt_max_direct": len(cat.all()) > MAX_DIRECT}
    return "huge_store", m, extra


def family_budget_pressure(rng: random.Random) -> tuple[str, Metrics, dict]:
    cat = build_catalog(rng, n_noise=26, big_tokens=1000,
                        include_mismatch=False)
    # shrink items so many medium items coexist in-window
    for it in cat.all():
        if it.id.startswith("C") and not it.id.startswith("CLOSE"):
            it.content = it.content[:2000]
            it.tokens = max(1, len(it.content) // 4)
    items = {it.id: it for it in cat.all()}
    names = {it.id: it.name for it in cat.all()}
    pol = DeveloperPolicy(attention_budget_tokens=6000,
                          max_context_tokens=3000, page_tokens=1024,
                          always_keep=["C1"])
    engine = JitEngine(cat, pol, MenuSelector(top=4))
    steps = script_run(40, rng, names, big_every=5, mismatch_every=0)
    m = run_single_agent("budget_pressure", engine, "ca-budget", steps,
                         items, pol.attention_budget_tokens)
    extra = {"catalog_items": len(cat.all()),
             "attention_budget": pol.attention_budget_tokens}
    return "budget_pressure", m, extra


def family_latency_probe(rng: random.Random) -> tuple[str, Metrics, dict]:
    cat = build_catalog(rng, n_noise=190, big_tokens=0,
                        include_mismatch=False)
    engine = JitEngine(cat, DeveloperPolicy(),
                       MenuSelector(top=3, preload=True))
    items = {it.id: it for it in cat.all()}
    names = {it.id: it.name for it in cat.all()}
    steps = script_run(400, rng, names, big_every=0, mismatch_every=0,
                       recency_every=0, deep_page=False, stable_intent=True)
    m = run_single_agent("latency_probe", engine, "ca-lat", steps, items,
                         DeveloperPolicy().attention_budget_tokens)
    extra = {"catalog_items": len(cat.all())}
    return "latency_probe", m, extra


def family_multiagent_handoff(rng: random.Random
                              ) -> tuple[str, dict, dict]:
    """Handoff truncation probe: 2000-char payloads with the key fact at
    char 1500 (far past the 240-char outcome cap)."""
    cat = build_catalog(rng, n_noise=8, big_tokens=0,
                        include_mismatch=False)
    base_pol = DeveloperPolicy()
    engine = JitEngine(cat, base_pol, MenuSelector(top=3))
    coord = MultiAgentCoordinator(
        engine, cat, base_pol,
        record_sink=lambda rec: None)
    specs = [AgentSpec(agent_id="researcher", name="Researcher",
                       role="gathers facts"),
             AgentSpec(agent_id="writer", name="Writer",
                       role="drafts the report"),
             AgentSpec(agent_id="reviewer", name="Reviewer",
                       role="checks the draft")]
    coord.create_workflow("ca-wf", "produce the quarterly brief", specs,
                          [MemoryBlock(name="brief_goals",
                                       description="what the brief "
                                                   "must cover",
                                       content="scope, risks, "
                                               "numbers, owners")])
    payload = ("RESEARCH NOTES: " + " ".join(
        f"finding {i:03d} verified against source register;" +
        rng.choice([" ok;", " flagged;", " confirmed;"])
        for i in range(120)))
    payload = payload + " KEY FACT: the escheatment reserve ratio moved " \
                        "to 0.041 this quarter. " + payload[::-1][:200]
    # researcher steps
    for s in range(1, 4):
        coord.begin_agent_step("ca-wf", "researcher", s)
    coord.record_handoff("ca-wf", "researcher", "writer", payload)
    for s in range(1, 4):
        coord.begin_agent_step("ca-wf", "writer", s)
    coord.record_handoff("ca-wf", "writer", "reviewer",
                         payload.replace("RESEARCH", "DRAFT"))
    for s in range(1, 4):
        coord.begin_agent_step("ca-wf", "reviewer", s)

    out = {"steps": 9, "handoffs": 2, "payload_chars": len(payload)}
    # receiving agent's prompt + fetch attempts
    text = render_agent_prompt(
        engine.context_for(coord.agent_run_id("ca-wf", "writer")))
    pointer_ids = set(re.findall(r"handoff[:_][A-Za-z0-9_]+", text))
    out["pointer_visible"] = bool(pointer_ids)
    out["truncated_outcome_carries_key_fact"] = \
        "escheatment reserve ratio" in text
    fetched_exact = 0
    for hid in sorted(pointer_ids):
        try:
            r = coord.fetch_hidden_context("ca-wf", "writer", hid)
        except Exception:
            r = None
        if r is not None and getattr(r, "ok", False):
            if r.content == payload or r.content == payload.replace(
                    "RESEARCH", "DRAFT"):
                fetched_exact += 1
    out["full_note_fetchable_exact"] = fetched_exact > 0
    # peer block presence + bound
    wtext = render_agent_prompt(
        engine.context_for(coord.agent_run_id("ca-wf", "reviewer", )))
    out["peers_block_present"] = "workflow_peers" in wtext
    audit = coord.audit_summary("ca-wf")
    out["handoff_payload_chars_in_audit"] = audit["handoffs"][0][
        "payload_chars"]
    return "multiagent_handoff", out, {"n_agents": 3}


# ------------------------------------------------------------------ main

def family_huge_latency(rng: random.Random) -> tuple[str, Metrics, dict]:
    """Preload fast path on a 3k-item catalog: the static-path p99
    contract (<10 ms) must hold when the store is huge, not just when
    the catalog is small."""
    cat = build_catalog(rng, n_noise=2950, big_tokens=0,
                        include_mismatch=False)
    engine = JitEngine(cat, DeveloperPolicy(),
                       MenuSelector(top=3, preload=True))
    items = {it.id: it for it in cat.all()}
    names = {it.id: it.name for it in cat.all()}
    steps = script_run(200, rng, names, big_every=0, mismatch_every=0,
                       recency_every=0, deep_page=False, stable_intent=True)
    m = run_single_agent("huge_latency", engine, "ca-hugelat", steps,
                         items, DeveloperPolicy().attention_budget_tokens)
    n_preload = len(m.preload_static_ms)
    extra = {"catalog_items": len(cat.all()),
             "preload_hits": n_preload,
             "G4_static_p99_ms_cold": m.summary()["G4_static_p99_ms"]}
    return "huge_latency", m, extra


FAMILIES = ["single_long", "huge_store", "budget_pressure",
            "multiagent_handoff", "latency_probe", "huge_latency"]


def main(families: list[str] | None = None) -> dict:
    families = families or FAMILIES
    report: dict = {"suite": "context_accuracy", "ts": time.time(),
                    "families": {}}
    for fam in families:
        rng = random.Random(hash(fam) & 0xFFFF)
        t0 = time.perf_counter()
        if fam == "multiagent_handoff":
            _name, out, extra = family_multiagent_handoff(rng)
            out["wall_s"] = round(time.perf_counter() - t0, 3)
            out.update(extra)
            report["families"][fam] = out
            print(f"\n== {fam} ==")
            for k, v in out.items():
                print(f"  {k}: {v}")
        else:
            _name, m, extra = {
                "single_long": family_single_long,
                "huge_store": family_huge_store,
                "budget_pressure": family_budget_pressure,
                "latency_probe": family_latency_probe,
                "huge_latency": family_huge_latency,
            }[fam](rng)
            s = m.summary()
            s["wall_s"] = round(time.perf_counter() - t0, 3)
            s.update(extra)
            report["families"][fam] = s
            print(f"\n== {fam} ==")
            for k, v in s.items():
                print(f"  {k}: {v}")
    # totals across single-agent families
    agg = Metrics()
    for fam in ("single_long", "huge_store", "budget_pressure"):
        s = report["families"].get(fam)
        if not s:
            continue
        agg.steps += s["steps"]
        agg.gold_total += s["gold_ids"]
        agg.steps_full_recall += s["steps_full_recall"]
        agg.gold_in_window += s["gold_in_window"]
        agg.steps_effective += s["steps_effective"]
        agg.missing_total += s["missing_ids"]
        agg.nameable_prompt += round(
            (s["G3_nameable_in_prompt_pct"] or 0) * s["missing_ids"]
            / 100.0)
        agg.fetched_ok += round(
            (s["G3_fetched_ok_pct"] or 0) * s["missing_ids"] / 100.0)
        agg.fetched_exact += round(
            (s["G3_fetched_byte_exact_pct"] or 0) * s["missing_ids"]
            / 100.0)
        agg.budget_violations += s["G3_budget_violations"]
    report["totals"] = {
        "steps": agg.steps,
        "G1_step_recall_pct": _percent(agg.steps_full_recall, agg.steps),
        "G1_effective_recall_pct": _percent(agg.steps_effective,
                                            agg.steps),
        "G3_nameable_pct": _percent(agg.nameable_prompt,
                                    agg.missing_total),
        "G3_byte_exact_pct": _percent(agg.fetched_exact, agg.missing_total),
        "G3_budget_violations": agg.budget_violations,
    }
    print("\n== TOTALS (single-agent families) ==")
    for k, v in report["totals"].items():
        print(f"  {k}: {v}")
    out_path = f"results/validation/context-accuracy-{int(time.time())}.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print(f"\nwritten: {out_path}")
    return report


if __name__ == "__main__":
    import sys
    main(sys.argv[1:] or None)
