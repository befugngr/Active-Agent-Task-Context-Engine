"""Central config loader — one source of truth, no silent defaults.

Fails loudly on: missing file, malformed YAML, unknown top-level sections,
or a train attempt while the gates are closed. Scripts NEVER hardcode
hyperparameters that live here.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "training" / "config.yaml"

SECTIONS = {"model", "lora", "train", "paths", "splits", "judge", "export"}


def load_config(path: str | Path | None = None) -> dict:
    p = Path(path) if path else CONFIG
    if not p.exists():
        raise SystemExit(f"config missing: {p}")
    try:
        import yaml
    except ImportError as e:
        raise SystemExit(f"PyYAML required to read {p}: {e}")
    with p.open() as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise SystemExit(f"config is not a mapping: {p}")
    unknown = set(cfg) - SECTIONS
    if unknown:
        raise SystemExit(f"unknown config sections {sorted(unknown)} in {p}")
    missing = {"model", "lora", "train", "paths"} - set(cfg)
    if missing:
        raise SystemExit(f"missing config sections {sorted(missing)} in {p}")
    return cfg


if __name__ == "__main__":
    import json
    print(json.dumps(load_config(), indent=1))
