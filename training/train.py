"""DEPRECATED entrypoint — the canonical trainer is 02_train.py.

This file remains as a compatibility shim so old commands keep working:

    modal run training/train.py --run-id run-001      (old)
    modal run training/02_train.py --run-id run-001   (canonical)

It contains NO training logic of its own — it execs the canonical trainer
so there is exactly one implementation (zero drift between two copies).
The trainer itself: config-driven (training/config.yaml), gated on 2
consecutive green validation days AND full judge verification.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    cmd = ["modal", "run", str(HERE / "02_train.py")] + sys.argv[1:]
    print("train.py is a shim; canonical trainer: 02_train.py")
    print("$ " + " ".join(cmd))
    return subprocess.call(cmd, cwd=HERE.parent)

if __name__ == "__main__":
    sys.exit(main())
