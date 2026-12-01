"""Training-data pipeline: fetch -> verify -> judge -> split -> format.

New modules (2026-11-14, the data-quality build):
  fetch_sources.py   real scraped material -> data/raw/ (provenance inside)
  verify.py          Stage 1+2: schema/execution + fact/grounding (programmatic)
  judge.py           Stage 3+4: trajectory-logic + best-in-class (LLM-as-judge,
                    real backend only; honest exit 2 when absent)
  splits.py          train/val/test carve-out (whole trajectories, never
                    mid-run) per the 80-90 / 5-10 / 5-10 contract
"""
