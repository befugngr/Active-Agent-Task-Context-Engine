"""REAL-model test subject — the anti-circularity piece.

An LLM (live hosted model via model/bridge) plays the agent: at every step
it CHOOSES the next workflow action from the legal successors, seeing only
the context the JIT runtime actually injected (closed-loop) or everything
(full-context baseline). It also declares its own stickiness and extra
needs — ad-hoc requirements decided by a real model, not by a scripted RNG.

The engine never sees this module; the eval harness passes `agent.decide`
as the closed-loop `steps` callable into JitRuntime.run().

Honest failure accounting: invalid model output gets ONE corrective retry,
then the trajectory aborts and is counted as a model error (never faked).
"""
from __future__ import annotations

import json
import random
import time

from engine.types import Step

SYSTEM_TEMPLATE = (
    "You are an AI agent working in {industry}. You execute a workflow one "
    "step at a time. Given your task, what you have done so far, the "
    "available next actions (each with the data/tools it uses), and the "
    "context you currently have, choose exactly ONE next action. Work the "
    "case THOROUGHLY through the workflow (typically 8-14 steps) before "
    "declaring it complete.\n"
    "Return ONLY a JSON object, no prose:\n"
    '{{"action": "<action id from the list>", '
    '"outcome": "<short label for what happened, e.g. ok/mismatch/urgent>", '
    '"sticky": ["<asset ids to keep in context for the next 2 steps>", ...], '
    '"extra_assets": ["<asset ids you need now beyond the action data>", '
    '...]}}\n'
    "Rules: sticky and extra_assets may be empty lists. Use only asset ids "
    "from your current context or the action descriptions. If the task is "
    "complete, return {{\"action\": null}}."
)


class LLMAgent:
    """Live test subject. decide(visible, i) -> Step | None."""

    def __init__(self, graph, bridge, industry_label: str, task: str,
                 max_steps: int = 18, temperature: float = 0.0,
                 window_range: tuple = (150.0, 1800.0), seed: int = 0):
        self.g = graph
        self.bridge = bridge
        self.industry = industry_label
        self.task = task
        self.max_steps = max_steps
        self.temperature = temperature
        self.window_range = window_range
        self.rng = random.Random(seed)
        self.system = SYSTEM_TEMPLATE.format(industry=industry_label)
        # run state
        self.current = graph.entry
        self.history: list[dict] = []
        self.n_steps = 0
        # honest accounting
        self.api_calls = 0
        self.model_errors = 0
        self.retries = 0
        self.invalid_decls = 0
        self.decision_latencies_ms: list[float] = []
        self.used_sticky: set = set()
        self.used_extra: set = set()
        self.last_raw_error: str = ""
        self.stop_reason: str = ""   # "done" | "max_steps" | "error" | ""

    # ------------------------------------------------------------------ prompt
    def _payload(self, visible: set) -> str:
        actions = []
        for t in self.g.successors(self.current):
            nd = self.g.nodes[t]
            actions.append({
                "id": t,
                "uses": sorted(nd.assets),
                "irreversible": bool(nd.atomic),
            })
        return json.dumps({
            "task": self.task,
            "done_so_far": self.history[-8:],
            "available_actions": actions,
            "your_current_context": sorted(visible),
        })

    def _parse(self, text: str):
        try:
            i, j = text.find("{"), text.rfind("}")
            if i < 0:
                return None
            obj = json.loads(text[i:j + 1])
        except (ValueError, TypeError):
            return None
        if not isinstance(obj, dict) or "action" not in obj:
            return None
        return obj

    # ------------------------------------------------------------------ decide
    def decide(self, visible: set, i: int) -> Step | None:
        """Closed-loop step source for JitRuntime.run(). The first decision
        is bootstrap with the entry node's closure (session onboarding)."""
        if i == 0:
            visible = set(visible) | self.g.closure_assets(self.current)
        succ = self.g.successors(self.current)
        if not succ:
            self.stop_reason = "done"       # reached a terminal node
            return None
        if self.n_steps >= self.max_steps:
            self.stop_reason = "max_steps"
            return None

        messages = [{"role": "system", "content": self.system}]
        feedback = None
        obj = None
        for attempt in (0, 1, 2):
            user = self._payload(visible)
            if feedback:
                user = ("CORRECTION: " + feedback + "\n\nReply with ONLY the "
                        "JSON object now.\n\n" + user)
            messages_call = messages + [{"role": "user", "content": user}]
            self.api_calls += 1
            t0 = time.perf_counter()
            resp = self.bridge.call(messages_call, timeout_s=150.0,
                                    temperature=self.temperature,
                                    max_tokens=800)
            self.decision_latencies_ms.append(
                round((time.perf_counter() - t0) * 1000, 1))
            if not resp.get("ok"):
                feedback = f"API error: {resp.get('error', 'unknown')}"
                continue
            raw = resp.get("content", "")
            obj = self._parse(raw)
            if obj is None:
                self.retries += 1
                self.last_raw_error = raw[-400:]
                feedback = ("Your last reply was not a valid JSON object with "
                            "an 'action' key (possibly truncated). Reply "
                            "with ONLY the compact JSON object.")
                continue
            action = obj.get("action")
            if action is None:
                self.stop_reason = "done"        # model says: task complete
                return None
            if action not in succ:
                self.retries += 1
                feedback = (f"'{action}' is not an available action. Choose "
                            f"one of: {succ}.")
                obj = None
                continue
            break
        if obj is None:
            self.model_errors += 1
            self.stop_reason = "error"
            return None                           # abort honestly
        if obj.get("action") is None:
            self.stop_reason = "done"             # model says: task complete
            return None

        chosen = obj["action"]
        outcome = str(obj.get("outcome") or "ok")[:40]

        # model-declared stickiness / extra needs (validated, counted)
        sticky, extra = [], []
        for a in (obj.get("sticky") or [])[:6]:
            if isinstance(a, str) and a in self.g.assets:
                sticky.append((a, 2))
            else:
                self.invalid_decls += 1
        for a in (obj.get("extra_assets") or [])[:6]:
            if isinstance(a, str) and a in self.g.assets:
                extra.append(a)
            else:
                self.invalid_decls += 1
        self.used_sticky.update(a for a, _ in sticky)
        self.used_extra.update(extra)

        # ground truth: what this step actually needs (closure + declarations)
        required = self.g.closure_assets(chosen) | set(extra) \
            | {a for a, _ in sticky}
        # writes: the chosen node's declared write entities (integration
        # contract — reads are never writes)
        writes = [(a, f"{self.g.name}|{a}|step{self.n_steps}")
                  for a in sorted(self.g.nodes[chosen].writes)]
        tlo, thi = self.window_range
        step = Step(
            node=chosen,
            arg_shape="text",
            outcome=outcome,
            required=required,
            sticky_decls=sticky,
            writes=writes,
            tool_ms=self.rng.uniform(tlo, thi),   # emulated tool window
            atomic=self.g.nodes[chosen].atomic,
        )
        self.history.append({"action": chosen, "outcome": outcome})
        self.current = chosen
        self.n_steps += 1
        return step

    # ------------------------------------------------------------------ open loop
    def run_full_context(self) -> list[Step]:
        """Baseline arm: the agent sees ALL assets at every step (no JIT).
        Returns the trajectory (real model choices)."""
        steps = []
        all_assets = set(self.g.assets)
        while True:
            s = self.decide(all_assets, len(steps))
            if s is None:
                break
            steps.append(s)
        return steps
