"""04_export_or_merge.py — merge LoRA adapters, export deployable artifacts.

Modal function: loads the LoRA adapter for a run from the weights Volume,
merges it back into the base weights (16-bit), writes the serving
checkpoint, and (optionally, config export.gguf) produces a GGUF artifact
for llama.cpp. Quantization beyond merged-16bit (fp8/AWQ for vLLM) happens
at SERVE time (training/serve.py owns the serving deployment) — this
script owns the weight artifacts.

Usage:
    modal run training/04_export_or_merge.py --run-id run-001
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import modal  # noqa: E402

from training.config import load_config  # noqa: E402

CFG = load_config()
REPO_ROOT = ROOT

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "unsloth",
        "torch",
        "transformers>=4.51.0",
        "peft",
        "accelerate",
        "bitsandbytes",
        "pyyaml",
    )
    .add_local_dir(str(REPO_ROOT), "/root/jit", copy=False)
)

weights_vol = modal.Volume.from_name(CFG["paths"]["weights_volume"],
                                     create_if_missing=True)

app = modal.App("jit-selector-export", image=image)


@app.function(
    gpu="L4",
    timeout=1 * 60 * 60,
    volumes={"/weights": weights_vol},
)
def export(run_id: str = "run-001") -> dict:
    import json
    from pathlib import Path

    from unsloth import FastLanguageModel

    cfg = load_config("/root/jit/training/config.yaml")
    run_dir = Path("/weights") / run_id
    meta_path = run_dir / "train_meta.json"
    if not meta_path.exists():
        raise SystemExit(f"no train_meta.json under {run_dir} — train first")
    meta = json.loads(meta_path.read_text())

    # load the BASE + adapter exactly as trained (fresh from base, then
    # the adapter — never a stacked checkpoint)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["model"]["base"],
        max_seq_length=cfg["model"]["max_seq_length"],
        load_in_4bit=False,          # merge needs full precision weights
        full_finetuning=False,
    )
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, str(run_dir),
                                      adapter_name="default")

    out = {"run_id": run_id, "artifacts": []}

    if cfg["export"]["merged_16bit"]:
        merged_dir = run_dir / "merged-16bit"
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged = model.merge_and_unload()
        merged.save_pretrained(str(merged_dir))
        tokenizer.save_pretrained(str(merged_dir))
        out["artifacts"].append({"kind": "merged-16bit",
                                 "path": str(merged_dir),
                                 "serves": "vLLM (training/serve.py)"})

    if cfg["export"]["gguf"]:
        gguf_dir = run_dir / "gguf"
        model.save_pretrained_gguf(str(gguf_dir), tokenizer,
                                   quantization_method="q8_0")
        out["artifacts"].append({"kind": "gguf-q8_0",
                                 "path": str(gguf_dir),
                                 "serves": "llama.cpp / Ollama"})

    out["base_model"] = meta["base_model"]
    out["frozen_system_prompt_sha256"] = meta["frozen_system_prompt_sha256"]
    weights_vol.commit()
    return out


@app.local_entrypoint()
def main(run_id: str = "run-001"):
    with app.run():
        print(export.remote(run_id=run_id))
