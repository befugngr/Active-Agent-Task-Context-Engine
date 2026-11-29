"""z-ai CLI backend — the off-the-shelf model for prompt-first validation.

EXACTLY the same select() contract as model.client.ModelClient (the Modal
vLLM client): frozen SYSTEM prompt verbatim, user prompt in, validated
Selection out. This is the backend the prompt-first validation loop runs on
before any money is spent fine-tuning the 8B selector — same prompts, same
parse, same enforcement; only the weights differ.

Talks to the real `z-ai chat` CLI (GLM) via subprocess with an output file
(OpenAI-compatible JSON). It never fabricates a response: CLI failure,
timeout, or unparseable output is retried with backoff, then raised as
ModelUnavailable — the engine's deterministic auto fallback takes over and
the failure is counted in the metrics.
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable

from .client import ModelUnavailable
from .prompt import FROZEN_SYSTEM_PROMPT, Selection, parse_model_output

Runner = Callable[[list[str], float], tuple[int, str, str, str]]
# runner(cmd, timeout_s) -> (returncode, stdout, stderr, output_file_text)


def _real_runner(cmd: list[str], timeout_s: float) -> tuple[int, str, str, str]:
    """The real subprocess runner. cmd[-1] is the -o output path."""
    out_path = Path(cmd[-1])
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout_s)
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as exc:
        return 127, "", str(exc), ""
    out_text = ""
    if out_path.exists():
        try:
            out_text = out_path.read_text()
        except OSError:
            out_text = ""
    return proc.returncode, proc.stdout, proc.stderr, out_text


class ZaiClient:
    def __init__(self, cli: str | None = None, timeout_s: float | None = None,
                 max_retries: int = 3, min_interval_s: float | None = None,
                 runner: Runner | None = None):
        self.cli = cli or os.environ.get("JIT_ZAI_CLI", "z-ai")
        self.timeout_s = (timeout_s if timeout_s is not None else
                          float(os.environ.get("JIT_ZAI_TIMEOUT", "180")))
        self.max_retries = max_retries
        self.min_interval_s = (min_interval_s if min_interval_s is not None
                               else float(os.environ.get("JIT_ZAI_MIN_INTERVAL",
                                                         "0")))
        self._runner = runner or _real_runner
        self.stats = {"calls": 0, "retries": 0, "failures": 0,
                      "latency_ms": [], "tokens_in": [], "tokens_out": [],
                      "model": "", "last_error": "", "last_failure": "",
                      "pace_interval_s": 0.0}
        self._last_call_ts = 0.0
        self._tmpdir = tempfile.mkdtemp(prefix="jit-zai-")
        # AIMD pacing: base interval is the configured floor; the current
        # interval doubles (+1s) on failure and halves on success, capped at
        # 30s — shared-API rate-limit hygiene (observed: sustained validation
        # bursts trip the provider's limits for tens of seconds at a time)
        self.base_interval_s = self.min_interval_s
        self.cur_interval_s = self.min_interval_s

    def _pace(self) -> None:
        """Pacing between real API calls. Disabled when the configured
        interval is 0 (unit tests); adaptive otherwise."""
        if self.cur_interval_s <= 0:
            return
        wait = self.cur_interval_s - (time.monotonic() - self._last_call_ts)
        if wait > 0:
            time.sleep(wait)
        self._last_call_ts = time.monotonic()
        self.stats["pace_interval_s"] = self.cur_interval_s

    def _throttle(self) -> None:
        if self.base_interval_s > 0:
            self.cur_interval_s = min(self.cur_interval_s * 2 + 1.0, 30.0)

    def _relax(self) -> None:
        if self.base_interval_s > 0 and \
                self.cur_interval_s > self.base_interval_s:
            self.cur_interval_s = max(self.base_interval_s,
                                      self.cur_interval_s * 0.5)

    def _build_cmd(self, user_prompt: str, out_path: str) -> list[str]:
        return [self.cli, "chat",
                "-p", user_prompt,
                "-s", FROZEN_SYSTEM_PROMPT,
                "-o", out_path]

    def select(self, user_prompt: str, catalog_ids: set[str]) -> Selection:
        """One selection call through the real CLI. Returns a validated
        Selection; raises ModelUnavailable only after retries are exhausted
        (unparseable-but-successful output is ALSO retried once, then given
        back as parse_ok=False so the caller decides)."""
        last_err = "no attempt made"
        sel: Selection | None = None
        for attempt in range(self.max_retries + 1):
            self._pace()
            out_path = str(Path(self._tmpdir) / f"out_{attempt}.json")
            cmd = self._build_cmd(user_prompt, out_path)
            self.stats["calls"] += 1
            t0 = time.perf_counter()
            rc, _stdout, stderr, out_text = self._runner(cmd, self.timeout_s)
            self.stats["latency_ms"].append(
                (time.perf_counter() - t0) * 1000.0)
            if rc == 0 and out_text:
                sel = self._parse(out_text, catalog_ids)
                if sel is not None and sel.parse_ok:
                    self.stats["last_error"] = ""
                    self._relax()
                    return sel
                last_err = ("model output unparseable"
                            if sel is not None else "empty CLI output file")
                if sel is None:
                    last_err = f"rc={rc} stderr={stderr[:200]}"
            else:
                sel = None
                last_err = f"rc={rc} stderr={stderr[:200] or 'timeout/missing'}"
                self.stats["failures"] += 1
            self.stats["last_error"] = last_err[:300]
            self.stats["last_failure"] = last_err[:300]
            self._throttle()
            if attempt < self.max_retries:
                self.stats["retries"] += 1
                # patient backoff on top of the AIMD pacing
                backoff = min(2.0 * (2 ** attempt), 20.0)
                time.sleep(backoff + random.uniform(0.5, 1.5))
        if sel is not None:
            # final attempt parsed the file but the JSON was unusable:
            # hand it back honestly as parse_ok=False (auto fallback covers)
            return sel
        raise ModelUnavailable(f"z-ai CLI failed after "
                               f"{self.max_retries + 1} attempts: {last_err}")

    def _parse(self, out_text: str, catalog_ids: set[str]) -> Selection | None:
        try:
            data = json.loads(out_text)
        except json.JSONDecodeError:
            return None
        choices = data.get("choices") or []
        if not choices:
            return None
        msg = (choices[0] or {}).get("message", {}) or {}
        content = msg.get("content", "")
        usage = data.get("usage", {}) or {}
        if usage.get("prompt_tokens") is not None:
            self.stats["tokens_in"].append(int(usage["prompt_tokens"]))
        if usage.get("completion_tokens") is not None:
            self.stats["tokens_out"].append(int(usage["completion_tokens"]))
        if data.get("model"):
            self.stats["model"] = str(data["model"])
        return parse_model_output(content, catalog_ids)
