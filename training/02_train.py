"""02_train.py — the fine-tune itself (Unsloth 4-bit QLoRA).

Reads every hyperparameter from training/config.yaml (no hardcoding here
beyond structure). The frozen prompts are IMPORTED from model/prompt.py,
never retyped.

The trainer runs through Modal (`modal run training/02_train.py`). The
training function itself is plain Unsloth + TRL with no Modal-specific
logic inside, so the same steps run on any GPU you have;
training/README.md lists the plain steps.

Before any GPU spend, check_gates() verifies that the dataset is present
and that its programmatic verification is clean. A checkout that runs
the daily validation loop (results/validation/gates.json present) also
honors the 2-consecutive-green-days rule. --force skips the checks.

Training contract (config-driven):
  - Qwen3-8B, 4-bit QLoRA, r=16 / alpha=16 / dropout 0, all 7 linear
    layers, gradient checkpointing "unsloth"
  - assistant-only loss (train_on_responses_only, ChatML markers)
  - lr 2e-4 cosine, warmup 3%, 2 epochs (hard cap 3)
  - fresh-from-base every run; eval_loss selects the best checkpoint
  - outputs: LoRA adapter + merged-16bit export to the weights Volume
"""
from __future__ import annotations

import json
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
        "transformers>=4.51.0",   # qwen3 architecture needs >=4.51
        "trl>=0.18.2,<=1.15.0",   # the range unsloth 2026.11.4 pins
        "datasets",
        "peft",
        "accelerate",
        "bitsandbytes",
        "pyyaml",
    )
    # the whole repo ships with the container (runtime-mounted, not baked):
    # the frozen prompts are IMPORTED from model/prompt.py, never retyped
    .add_local_dir(str(REPO_ROOT), "/root/jit", copy=False)
)

data_vol = modal.Volume.from_name(CFG["paths"]["data_volume"],
                                  create_if_missing=True)
weights_vol = modal.Volume.from_name(CFG["paths"]["weights_volume"],
                                     create_if_missing=True)

app = modal.App("jit-selector-qlora", image=image)

# Qwen3 ChatML template parts — the model's own turn markers, used by
# train_on_responses_only to mask everything except the assistant turn.
INSTRUCTION_PART = "<|im_start|>user\n"
RESPONSE_PART = "<|im_start|>assistant\n"


def check_gates() -> None:
    """Loud, not lenient. Verifies what ships with this repo before GPU
    spend, and honors extra gates only when your checkout has them."""
    processed = REPO_ROOT / "training" / "data" / "processed"
    for key in ("train_file", "val_file"):
        path = REPO_ROOT / CFG["paths"][key]
        if not path.exists() or path.stat().st_size == 0:
            raise SystemExit(f"GATE CLOSED: {path} missing or empty — the "
                             "dataset must be present (training/README.md)")
    verify = processed / "verify_report.json"
    if verify.exists():
        v = json.loads(verify.read_text())
        if not v.get("all_verified"):
            raise SystemExit("GATE CLOSED: verify_report.json is not "
                             "clean — rebuild the dataset with "
                             "python3 -m training.01_prepare_data")
    judge = processed / "judge_report.json"
    if judge.exists():
        j = json.loads(judge.read_text())
        print(f"judge: coverage {j.get('coverage')} over "
              f"{j.get('n_trajectories')} trajectories "
              f"(status {j.get('status')}); extend it any time with "
              "python3 -m training.pipeline.judge")
    # the daily validation loop's gate: enforced only where that loop runs
    gates_file = REPO_ROOT / "results" / "validation" / "gates.json"
    if gates_file.exists():
        gates = json.loads(gates_file.read_text())
        if gates.get("consecutive_green", 0) < 2:
            raise SystemExit(
                f"GATE CLOSED: consecutive_green="
                f"{gates.get('consecutive_green', 0)} (need 2) — no training")


@app.function(
    gpu=CFG["train"]["gpu"],
    timeout=2 * 60 * 60,
    volumes={"/data": data_vol, "/weights": weights_vol},
)
def train(run_id: str = "run-001") -> dict:
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, "/root/jit")   # the mounted repo (config + prompts)
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only

    from training.config import load_config
    cfg = load_config("/root/jit/training/config.yaml")

    # ---- model: 4-bit QLoRA, fresh from base every time ---------------
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["model"]["base"],
        max_seq_length=cfg["model"]["max_seq_length"],
        load_in_4bit=cfg["lora"]["load_in_4bit"],
        full_finetuning=False,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg["lora"]["r"],
        target_modules=[t + "_proj" for t in cfg["lora"]["target_modules"]],
        lora_alpha=cfg["lora"]["alpha"],
        lora_dropout=cfg["lora"]["dropout"],
        bias="none",
        random_state=cfg["train"]["seed"],
        use_rslora=False,
        loftq_config=None,
        use_gradient_checkpointing="unsloth",
    )

    # ---- data: chat JSONL from the data volume ------------------------
    def load_split(name: str) -> Dataset:
        rows = []
        path = Path("/data") / name
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                rows.append({"text": tokenizer.apply_chat_template(
                    row["messages"], tokenize=False)})
        return Dataset.from_list(rows)

    train_ds = load_split("train.jsonl")
    val_ds = load_split("val.jsonl")     # overfitting watch, not training

    # ChatML guard: fail BEFORE GPU spend if the template is not Qwen3's
    first_text = train_ds[0]["text"]
    assert "<|im_start|>user" in first_text and \
        "<|im_start|>assistant" in first_text, \
        "ChatML markers missing from rendered text — wrong tokenizer or " \
        "template; ABORT before spend"

    # ---- trainer -------------------------------------------------------
    cfg_t = cfg["train"]
    sft_cfg = SFTConfig(
        output_dir=f"/tmp/checkpoints/{run_id}",
        dataset_text_field="text",
        max_length=cfg["model"]["max_seq_length"],
        packing=False,
        per_device_train_batch_size=cfg_t["per_device_batch"],
        gradient_accumulation_steps=cfg_t["grad_accum"],
        num_train_epochs=cfg_t["epochs"],
        learning_rate=cfg_t["learning_rate"],
        lr_scheduler_type="cosine",
        warmup_ratio=cfg_t["warmup_ratio"],
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=cfg_t["eval_steps"],
        save_strategy="steps",
        save_steps=cfg_t["eval_steps"],
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=cfg_t["seed"],
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=sft_cfg,
    )

    # assistant-only loss: mask everything except the response part
    trainer = train_on_responses_only(
        trainer,
        instruction_part=INSTRUCTION_PART,
        response_part=RESPONSE_PART,
    )

    # verify the masking is real before spending GPU hours
    sample = tokenizer.decode(
        [t if t != -100 else tokenizer.pad_token_id
         for t in trainer.train_dataset[0]["labels"]])
    assert RESPONSE_PART.strip() in sample, \
        "assistant-only masking failed sanity check — ABORT before spend"

    trainer.train()   # fresh-from-base: no resume_from_checkpoint, ever

    # ---- persist to the weights volume ---------------------------------
    out_dir = Path("/weights") / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))            # LoRA adapter
    tokenizer.save_pretrained(str(out_dir))
    # merged 16-bit export — the SERVING checkpoint (04_export quantizes)
    model.save_pretrained_merged(str(out_dir / "merged-16bit"), tokenizer,
                                 save_method="merged_16bit")
    from model.prompt import system_prompt_sha256
    with (out_dir / "train_meta.json").open("w") as f:
        json.dump({
            "run_id": run_id, "base_model": cfg["model"]["base"],
            "chat_template": cfg["model"]["chat_template"],
            "r": cfg["lora"]["r"], "lora_alpha": cfg["lora"]["alpha"],
            "lora_dropout": cfg["lora"]["dropout"],
            "learning_rate": cfg_t["learning_rate"],
            "epochs": cfg_t["epochs"],
            "max_seq_length": cfg["model"]["max_seq_length"],
            "n_train": len(train_ds), "n_val": len(val_ds),
            "best_metric": trainer.state.best_metric,
            "merged_checkpoint": str(out_dir / "merged-16bit"),
            "frozen_system_prompt_sha256": system_prompt_sha256(),
        }, f, indent=2)
    weights_vol.commit()
    return {"run_id": run_id,
            "best_eval_loss": trainer.state.best_metric,
            "checkpoint": str(out_dir),
            "merged_checkpoint": str(out_dir / "merged-16bit")}


@app.local_entrypoint()
def main(run_id: str = "run-001", force: bool = False):
    if not force:
        check_gates()      # local gate check BEFORE any Modal spin-up
    with app.run():
        print(train.remote(run_id=run_id))
