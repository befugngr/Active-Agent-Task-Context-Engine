"""Model tier: frozen prompts + selectable backends.

Backends (same select() contract, same frozen prompts — only weights differ):
  - ModelClient: OpenAI-compatible HTTP (vLLM on Modal, the fine-tuned 8B)
  - ZaiClient:   the z-ai CLI (off-the-shelf GLM) for prompt-first validation

make_model_backend() resolves the backend from the environment:
  JIT_MODEL_URL set          -> ModelClient (vLLM/Modal endpoint)
  JIT_MODEL_BACKEND=zai      -> ZaiClient
  neither, but z-ai CLI present -> ZaiClient (validation default)
  neither                    -> None (engine runs auto-fallback only)
"""
import shutil

from .client import ModelClient, ModelUnavailable
from .prompt import (FROZEN_SYSTEM_PROMPT, Selection, build_user_prompt,
                     parse_model_output, system_prompt_sha256)
from .zai import ZaiClient

__all__ = ["ModelClient", "ModelUnavailable", "ZaiClient",
           "FROZEN_SYSTEM_PROMPT", "Selection", "build_user_prompt",
           "parse_model_output", "system_prompt_sha256",
           "make_model_backend"]


def make_model_backend():
    """Resolve the model backend from env. Returns a backend or None; the
    caller decides how to report a None (the engine degrades to the
    deterministic auto selection, honestly counted)."""
    import os
    if os.environ.get("JIT_MODEL_URL"):
        return ModelClient()
    if os.environ.get("JIT_MODEL_BACKEND", "").lower() == "zai":
        return ZaiClient()
    if shutil.which(os.environ.get("JIT_ZAI_CLI", "z-ai")):
        return ZaiClient()
    return None
