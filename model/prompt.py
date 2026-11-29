"""Frozen prompt pair for the 8B selector/predictor model.

FROZEN_SYSTEM_PROMPT is the fixed rulebook. Its sha256 is unit-tested to be
stable — changing the rulebook is a deliberate act (re-hash + re-freeze +
re-validate), never an accident. The USER layout is a deterministic JSON
object built by compiler.context.compile_step_context.

Output contract (strict JSON, no prose):
    {"include":       ["<catalog id>", ...],   # what THIS step needs
     "preload_next":  ["<catalog id>", ...],   # what the NEXT step will need
     "rationale":     "<one line>"}
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

FROZEN_SYSTEM_PROMPT = """\
You are the context selector for an AI agent. The agent's context is wiped \
at every step. Your ONLY job is to decide, from the indexed catalog in the \
user message, (1) which items the agent needs for the CURRENT step and \
(2) which items to preload for the NEXT step.

RULES:
1. Output strict JSON only. No markdown, no prose outside JSON.
2. NEVER invent ids. Every id in "include" and "preload_next" MUST come \
from the catalog in the user message. If you are unsure, omit rather than \
invent.
3. Obey developer_overrides exactly: never include an id listed in \
never_include; always include ids listed in always_keep if they appear in \
the catalog; if phase_policy is given, restrict choices to its ids.
4. Be SURGICAL. Include only the items the CURRENT step clearly needs to \
act, given the user_message, the phase, and last_action_outcome. The agent \
can recall a missing item later with fetch_hidden_context, so a miss costs \
one lookup — but every extra item burns context in every step. A typical \
step needs 1-4 items (plus always_keep). Do not pad.
5. If last_action_outcome is an ERROR, select what the RECOVERY path needs \
(the fallback tool and the policy or runbook that governs it), not the \
tools of the path that just failed.
6. preload_next should be small (0-4 items): only items the next step is \
likely to need given the phase progression and the current outcome.
7. "rationale" is one short sentence.

OUTPUT FORMAT:
{"include": ["<id>", ...], "preload_next": ["<id>", ...], "rationale": "..."}
"""


def system_prompt_sha256() -> str:
    return hashlib.sha256(FROZEN_SYSTEM_PROMPT.encode()).hexdigest()


def build_user_prompt(payload: dict) -> str:
    """Serialize the USER layout deterministically (sorted keys, compact)."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


@dataclass
class Selection:
    """Validated model output. parse_ok=False means the raw text was not
    usable; hallucinated ids are stripped and reported, never passed on."""
    include: list[str] = field(default_factory=list)
    preload_next: list[str] = field(default_factory=list)
    rationale: str = ""
    parse_ok: bool = True
    error: str = ""
    rejected_ids: list[str] = field(default_factory=list)


def parse_model_output(text: str, catalog_ids: set[str]) -> Selection:
    """Parse + validate the model's JSON. Never raises: garbage in ->
    parse_ok=False; ids outside the catalog are hallucinations -> stripped
    into rejected_ids (the wrapper's fetch_hidden_context safety net covers
    the recall gap)."""
    if not text or not text.strip():
        return Selection(parse_ok=False, error="empty output")
    raw = text.strip()
    # tolerate a single fenced block if a model adds one despite the rules
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        return Selection(parse_ok=False, error=f"invalid JSON: {exc}")
    if not isinstance(obj, dict):
        return Selection(parse_ok=False, error="output is not a JSON object")

    def _id_list(key: str) -> tuple[list[str], list[str]]:
        v = obj.get(key, [])
        if not isinstance(v, list):
            return [], [key]
        good: list[str] = []
        bad: list[str] = []
        for x in v:
            if isinstance(x, str) and x in catalog_ids:
                good.append(x)
            elif isinstance(x, str):
                bad.append(x)
        return good, bad

    include, rej1 = _id_list("include")
    preload, rej2 = _id_list("preload_next")
    rationale = obj.get("rationale", "")
    if not isinstance(rationale, str):
        rationale = ""
    return Selection(include=include, preload_next=preload,
                     rationale=rationale[:300], parse_ok=True,
                     rejected_ids=rej1 + rej2)
