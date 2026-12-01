"""Dataset spec for the 8B selector fine-tune — quotas, mix, holdouts, seeds.

Everything here is a deliberate, recorded decision. The generator
(training/generate.py) reads ONLY this module for policy; the dataset card
reports what was actually produced (measured, never assumed).
"""
from __future__ import annotations

from pathlib import Path

_TRAINING = Path(__file__).resolve().parent

# ---------------------------------------------------------------- paths
# raw/  = untouched fetched material (provenance inside every file)
# processed/ = the published dataset (chat JSONL + reports), built by
#               01_prepare_data.py; the superseded v1 build is not shipped
DATA_RAW = _TRAINING / "data" / "raw"
DATA_PROCESSED = _TRAINING / "data" / "processed"

# ---------------------------------------------------------------- seeds
# Fixed, never-reused derivation seeds (distinct domain from validation days,
# which use "jit-validation:{date}:{nonce}"). Recorded here so every dataset
# build is reproducible byte-for-byte.
TRAIN_SEED = 20261113
EVAL_SEED = 20261114
STRESS_SEED = 20261115
SEED_DOMAIN = "jit-training"

# ---------------------------------------------------------------- splits
# Steps (examples) per split. A scenario has 2-5 steps; the generator targets
# scenario counts, the card reports measured example counts.
#
# 2026-11-14 (data-quality build): bounds widened to absorb the new real
# toolsets (tau2/retail, mcp fetch/memory, lovable_tools) + the negative-
# example quota. Still inside the evidence-backed band for a narrow
# single-turn task (LIMA ~1k for alignment; 500-2k measurable on narrow
# tasks; 5-20k for broader behavior) — we deliberately stay in the low
# thousands: quality over volume is the contract.
TARGET = {
    "train_examples": (3500, 5200),   # widened from (3000, 4500)
    "eval_examples": (300, 500),
    "stress_examples": (80, 120),
    "val_fraction": 0.07,             # carve-out from the TRAIN stream,
                                      # whole trajectories only (80-90/5-10/5-10
                                      # contract: train~85 / val~7 / test=eval)
    "train_synthetic_scenarios": 700,   # 12 non-held-out industries
    "train_real_scenarios": 640,        # real-material trajectories across
                                        # git/fetch/memory/tau2_retail/lovable
    "eval_industry_scenarios": 50,     # 4 held-out industries
    "eval_real_scenarios": 75,          # held-out filesystem/airline/telecom
    "negative_scenario_fraction": 0.07, # explicit negative examples in the
                                        # train stream (refusal/empty-target)
}

# ---------------------------------------------------------------- holdouts
# Four WHOLE industries never seen in training (eval-only). Fixed set, chosen
# deterministically (last four alphabetically of the 16) and frozen here.
HOLDOUT_INDUSTRIES = [
    "revops",
    "software_devops",
    "supply_chain_procurement",
    "telecom_helpdesk",
]

# Entire toolsets held out: these real sources appear ONLY in eval/stress
# splits (train never sees them, not even as distractors). Filesystem (v1)
# + the 2026-11-14 additions: tau2 airline + telecom (customer-service
# toolkits for the held-out telecom_helpdesk-adjacent flows) and the
# Windsurf prompt blocks (eval-only persona vocabulary).
HOLDOUT_TOOLSETS = [
    "mcp_filesystem",
    "tau2_airline",
    "tau2_telecom",
    "sysprompt_windsurf",
]

# Real toolsets the TRAIN split may draw from (everything else real is
# eval-only). One list, checked by the verification stage.
TRAIN_TOOLSETS = [
    "mcp_git",
    "mcp_fetch",
    "mcp_memory",
    "tau2_retail",
    "lovable_tools",
]

# System-prompt [P] blocks per split (disjoint by source file so no
# persona vocabulary crosses the train/eval boundary).
PERSONA_SOURCES = {
    "train": ["sysprompt_devin", "sysprompt_lovable"],
    "eval": ["sysprompt_windsurf"],
}

# Real error reports are split by repo so no error text crosses splits:
# Redis reports -> train; CPython reports -> eval+stress.
ERROR_REPORT_SPLIT = {"train": ["redis/redis"], "eval": ["python/cpython"]}

# ---------------------------------------------------------------- mix
# Target fraction of TRAIN examples whose catalog is built from real scraped
# material (hindsight trajectories over real MCP tools / tau2 tools /
# lovable schemas / real error texts / real persona [P] blocks).
# The card reports the MEASURED fraction; if it lands outside this band the
# generator must be re-balanced, never the card edited.
REAL_MIX_BAND = (0.40, 0.50)

# ---------------------------------------------------------------- negative examples
# Explicit negative / boundary examples in the train stream (in addition to
# error-recovery scenarios): the model must learn when the right answer is
# an EMPTY include (refusal to pad) and that never_include is absolute.
# Three kinds, equal thirds of the quota:
#   irrelevant_catalog   every candidate is noise for this step -> include []
#   privacy_refusal      the asked-for item is never_include -> include []
#   out_of_scope_request user names tools that do not exist in the catalog
#                        -> include [] (never invent ids)
NEGATIVE_KINDS = ["irrelevant_catalog", "privacy_refusal",
                  "out_of_scope_request"]

# ---------------------------------------------------------------- scenario mix
# Same mix as the validation corpus (the 4AM loop contract).
KIND_MIX = {"clean": 0.30, "error_recovery": 0.25, "overrides": 0.25,
            "multi_intent": 0.10, "high_noise": 0.10}

# ---------------------------------------------------------------- stress set
# Quotas are SCENARIO counts; each scenario contributes 2-5 step examples.
# Sized so the stress split lands inside stress_examples (80, 120).
STRESS_QUOTAS = {
    "pool50": 12,          # 50+ candidate catalogs (prefilter engaged)
    "cascading_errors": 8,   # 403 -> 404 -> 500 -> empty chains
    "conflicting_overrides": 5,  # id in BOTH always_keep and never_include
    "multi_intent_turn": 5,      # intent changes mid-run
}

# ---------------------------------------------------------------- format
MAX_SEQ_LENGTH = 8192      # 4096-8192 band from the spec; user prompts are
                            # 1-3k tokens, labels tiny; 8192 gives headroom
NGRAM_N = 8                    # contamination check granularity
NGRAM_CONTAINMENT_MAX = 0.30   # eval-vs-train content containment cap
                                # (hits/|eval grams| — a containment ratio,
                                # not a symmetric Jaccard; named honestly)
