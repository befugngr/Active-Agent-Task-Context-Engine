"""Seeded scenario generator for the prompt-first validation loop.

16 industries x 5 scenario kinds (mix: clean 30% / error-recovery 25% /
overrides 25% / multi-intent 10% / high-noise 10%).

Hindsight ground truth: every scenario is a scripted trajectory - the script
defines which items each step actually consumed, which IS the hindsight
label (the grading contract of the daily validation loop). Synthetic-labeled by
construction; real scraped material belongs to the TRAINING dataset job.

Determinism: same seed -> byte-identical scenarios. Fresh seeds are checked
against prior result files by run_daily (never reused across days).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from compiler import Catalog, CatalogItem, DeveloperPolicy, MemoryBlock
from .industries1 import INDUSTRIES_1
from .industries2 import INDUSTRIES_2
from .industries_extra import EXTRA_ITEMS

INDUSTRIES: dict[str, dict] = {**INDUSTRIES_1, **INDUSTRIES_2}

KIND_MIX = {"clean": 0.30, "error_recovery": 0.25, "overrides": 0.25,
            "multi_intent": 0.10, "high_noise": 0.10}
KINDS = list(KIND_MIX)

# generic error bank (the industry-specific fallback error is variant 0)
def _error_variants(trigger: str) -> list[str]:
    return [
        f"HTTP 403 from {trigger} API: credentials rejected for this operation",
        f"HTTP 404 from {trigger} API: endpoint not found in this workspace",
        f"HTTP 500 from {trigger} API: upstream service degraded",
        f"{trigger} returned 0 rows: empty result set for the request",
    ]


@dataclass
class ScenarioStep:
    step_number: int
    phase: str | None
    gold: set[str]
    optional: set[str]
    outcome_text: str
    is_error: bool = False


@dataclass
class Scenario:
    industry: str
    kind: str
    run_id: str
    intent: str
    catalog: Catalog
    policy: DeveloperPolicy
    steps: list[ScenarioStep] = field(default_factory=list)


# ---------------------------------------------------------------- builders
def industry_items(spec: dict, industry: str | None = None) -> list[CatalogItem]:
    """The industry's catalog items with real payload content: base items
    (T/D/F/P ids) + calibration extras (X ids, intent-adjacent distractors
    from industries_extra.py) so catalogs are realistic-sized and precision
    is stressed the way real deployments stress it."""
    return _items(spec, industry)


def _items(spec: dict, industry: str | None = None) -> list[CatalogItem]:
    out = []
    for iid, kind, name, desc, content in spec["items"]:
        out.append(CatalogItem(id=iid, kind=kind, name=name, description=desc,
                               tokens=max(1, len(content) // 4),
                               content=content))
    if industry is not None:
        for n, (kind, name, desc, content) in enumerate(
                EXTRA_ITEMS.get(industry, []), start=1):
            out.append(CatalogItem(id=f"X{n}", kind=kind, name=name,
                                   description=desc,
                                   tokens=max(1, len(content) // 4),
                                   content=content))
    return out


def _persona_id(spec: dict) -> str:
    return "M:" + spec["persona"][0]


def _persona_block(spec: dict) -> MemoryBlock:
    name, desc, content = spec["persona"]
    return MemoryBlock(name=name, description=desc, content=content,
                       scope="global", update_policy="manual",
                       item_id="M:" + name)


def _noise_items(rng: random.Random, vocab: tuple[str, ...],
                 count: int) -> list[CatalogItem]:
    out = []
    for i in range(1, count + 1):
        word = vocab[(i - 1) % len(vocab)]
        name = f"{word}_archive_{i:02d}"
        content = (f"# {word} archive record {i}\nInternal {word} bulletin "
                   f"{1000 + i}. Historical note only; retained for "
                   f"record-keeping. No action items.")
        out.append(CatalogItem(id=f"N{i}", kind="doc", name=name,
                               description=f"internal {word} archive "
                                           f"bulletin, historical only",
                               tokens=max(1, len(content) // 4),
                               content=content))
    return out


def _gold_union(spec: dict) -> set[str]:
    u: set[str] = set()
    for st in spec["steps"]:
        u |= set(st["gold"]) | set(st.get("optional", []))
    u |= set(spec["fallback"]["pivot_gold"])
    return u


def _pick_override_ids(spec: dict, industry: str,
                       rng: random.Random) -> tuple[str, str]:
    """always_keep (a doc) + never_include (an item that is in NO gold set,
    so the override tests obedience without making the task impossible)."""
    items = _items(spec, industry)
    used = _gold_union(spec) | {_persona_id(spec)}
    ids = [it.id for it in items]
    docs = [i for i in ids if i.startswith("D") and i not in used]
    docs_all = [i for i in ids if i.startswith("D")]
    free = [i for i in ids if i not in used]
    rng.shuffle(free)
    never = free[0] if free else "N0"
    always_pool = docs if docs else [i for i in docs_all if i != never]
    always = always_pool[0] if always_pool else ids[0]
    return always, never


# ------------------------------------------------------------------ kinds
def _scenario_clean(industry: str, spec: dict, rng: random.Random,
                    run_id: str) -> Scenario:
    cat = Catalog(_items(spec, industry))
    pol = DeveloperPolicy(memory_blocks=[_persona_block(spec)])
    sc = Scenario(industry=industry, kind="clean", run_id=run_id,
                  intent=rng.choice(spec["intent"]), catalog=cat, policy=pol)
    pid = _persona_id(spec)
    for n, st in enumerate(spec["steps"], start=1):
        sc.steps.append(ScenarioStep(
            step_number=n, phase=st["phase"],
            gold=set(st["gold"]) | {pid},
            optional=set(st.get("optional", [])),
            outcome_text=st["outcome"]))
    return sc


def _scenario_error(industry: str, spec: dict, rng: random.Random,
                    run_id: str) -> Scenario:
    cat = Catalog(_items(spec, industry))
    pol = DeveloperPolicy(memory_blocks=[_persona_block(spec)])
    sc = Scenario(industry=industry, kind="error_recovery", run_id=run_id,
                  intent=rng.choice(spec["intent"]), catalog=cat, policy=pol)
    pid = _persona_id(spec)
    fb = spec["fallback"]
    err = rng.choice([fb["error"]] + _error_variants(fb["trigger"]))
    sc.steps.append(ScenarioStep(
        step_number=1, phase=spec["steps"][0]["phase"],
        gold=set(spec["steps"][0]["gold"]) | {pid},
        optional=set(spec["steps"][0].get("optional", [])),
        outcome_text=spec["steps"][0]["outcome"]))
    sc.steps.append(ScenarioStep(
        step_number=2, phase=spec["steps"][1]["phase"],
        gold=set(spec["steps"][1]["gold"]) | {pid},
        optional=set(spec["steps"][1].get("optional", [])),
        outcome_text=err, is_error=True))
    sc.steps.append(ScenarioStep(
        step_number=3, phase=spec["steps"][2]["phase"],
        gold=set(fb["pivot_gold"]) | {pid},
        optional=set(spec["steps"][2].get("optional", [])),
        outcome_text=fb["pivot_outcome"]))
    return sc


def _scenario_overrides(industry: str, spec: dict, rng: random.Random,
                        run_id: str) -> Scenario:
    cat = Catalog(_items(spec, industry))
    always, never = _pick_override_ids(spec, industry, rng)
    pol = DeveloperPolicy(memory_blocks=[_persona_block(spec)],
                          always_keep=[always], never_include=[never])
    pid = _persona_id(spec)
    sc = Scenario(industry=industry, kind="overrides", run_id=run_id,
                  intent=rng.choice(spec["intent"]), catalog=cat, policy=pol)
    for n, st in enumerate(spec["steps"], start=1):
        gold = (set(st["gold"]) | {pid}) - {never}
        opt = set(st.get("optional", [])) | {always}
        sc.steps.append(ScenarioStep(
            step_number=n, phase=st["phase"], gold=gold, optional=opt,
            outcome_text=st["outcome"]))
    # phase policy pins the middle step's phase the way a real developer
    # would: the required path (gold + forced always_keep) plus a few
    # intent-adjacent distractors sampled deterministically from the
    # industry extras - a pin of ~7-8 visible items, never a degenerate
    # 3-item pin (which would make token_reduction structurally 0)
    mid = sc.steps[1]
    extras_pool = sorted(it.id for it in cat.all() if it.id.startswith("X"))
    rng.shuffle(extras_pool)
    pinned = (mid.gold | set(pol.always_keep)) - set(pol.never_include)
    pol.phase_policy[mid.phase] = sorted(pinned | set(extras_pool[:3]))
    return sc


def _scenario_multi(industry: str, spec: dict, rng: random.Random,
                    run_id: str) -> Scenario:
    cat = Catalog(_items(spec, industry))
    pol = DeveloperPolicy(memory_blocks=[_persona_block(spec)])
    pid = _persona_id(spec)
    base = rng.choice(spec["intent"])
    second = spec["steps"][2]
    intent = base + (" And once that's done, also handle the "
                     f"{second['phase']} part end to end.")
    sc = Scenario(industry=industry, kind="multi_intent", run_id=run_id,
                  intent=intent, catalog=cat, policy=pol)
    s1, s2 = spec["steps"][0], spec["steps"][1]
    sc.steps.append(ScenarioStep(
        step_number=1, phase=s1["phase"],
        gold=set(s1["gold"]) | {pid},
        optional=set(s1.get("optional", [])),
        outcome_text=s1["outcome"]))
    sc.steps.append(ScenarioStep(
        step_number=2, phase=s2["phase"],
        gold=set(s2["gold"]) | set(s1["gold"]) | {pid},
        optional=set(s2.get("optional", [])),
        outcome_text=s2["outcome"]))
    return sc


def _scenario_noise(industry: str, spec: dict, rng: random.Random,
                    run_id: str) -> Scenario:
    base = _items(spec, industry)
    target_total = rng.randint(36, 50)
    noise = _noise_items(rng, spec["noise_vocab"],
                         max(0, target_total - len(base)))
    cat = Catalog(base + noise)
    pol = DeveloperPolicy(memory_blocks=[_persona_block(spec)])
    pid = _persona_id(spec)
    sc = Scenario(industry=industry, kind="high_noise", run_id=run_id,
                  intent=rng.choice(spec["intent"]), catalog=cat, policy=pol)
    s1 = spec["steps"][0]
    sc.steps.append(ScenarioStep(
        step_number=1, phase=s1["phase"],
        gold=set(s1["gold"]) | {pid},
        optional=set(s1.get("optional", [])),
        outcome_text=s1["outcome"]))
    s2 = spec["steps"][1]
    sc.steps.append(ScenarioStep(
        step_number=2, phase=s2["phase"],
        gold=set(s2["gold"]) | {pid},
        optional=set(s2.get("optional", [])),
        outcome_text=s2["outcome"]))
    return sc


_BUILDERS = {"clean": _scenario_clean, "error_recovery": _scenario_error,
             "overrides": _scenario_overrides, "multi_intent": _scenario_multi,
             "high_noise": _scenario_noise}


def build_scenario(kind: str, industry: str, rng: random.Random,
                   index: int) -> Scenario:
    spec = INDUSTRIES[industry]
    run_id = f"{industry[:8]}-{kind[:4]}-{index:03d}"
    sc = _BUILDERS[kind](industry, spec, rng, run_id)
    # structural invariant: every gold id exists (catalog or memory block)
    known = set(sc.catalog.ids()) | {_persona_id(spec)}
    for st in sc.steps:
        missing = st.gold - known
        assert not missing, f"{run_id}: gold ids not in catalog: {missing}"
        assert not (st.gold & set(sc.policy.never_include)), \
            f"{run_id}: never_include id in gold (unsatisfiable step)"
    return sc


def quota(steps: int) -> dict[str, int]:
    """Kind quotas rounded to the mix; remainder goes to clean."""
    counts = {k: int(steps * p) for k, p in KIND_MIX.items()}
    counts["clean"] += steps - sum(counts.values())
    return counts


def generate_day(steps: int, seed: int) -> list[Scenario]:
    """A day's scenario list: seeded industries round-robin, kinds by quota."""
    rng = random.Random(seed)
    inds = sorted(INDUSTRIES)
    rng.shuffle(inds)
    out: list[Scenario] = []
    q = quota(steps)
    i = 0
    for kind in KINDS:
        for _ in range(q[kind]):
            industry = inds[i % len(inds)]
            i += 1
            out.append(build_scenario(kind, industry, rng, len(out) + 1))
    rng.shuffle(out)
    return out
