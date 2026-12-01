# Training the selection model

This folder builds and trains the small model that reads the context menu
and returns item ids. The original selector was a fine-tuned Qwen3 8B,
trained with QLoRA (rank 16, two epochs) on the dataset included here.

## What is included

- The full pipeline: generating a dataset, verifying it, training,
  evaluating, and exporting.
- The dataset used for the original fine-tune, in `data/processed/`:
  4,026 examples in chat format (measured; see
  [DATASET_CARD.md](DATASET_CARD.md)), split into train (3,334),
  validation (252), test (359), and stress (81). Every source and license
  is listed in the dataset card.

Two reports sit next to the splits. `verify_report.json` is the
programmatic verification of the full 4,583-example build — every split
shipped here passed it — and it is clean.
`judge_report.json` is the LLM-as-judge run over the data. It is
resumable, so you can extend its coverage any time with
`python3 -m training.pipeline.judge`.

## Training on the included dataset

`02_train.py` runs the fine-tune. It reads every setting from
`config.yaml`: Qwen3 8B base, 4-bit QLoRA with rank 16, two epochs,
learning rate 2e-4, and training on the assistant turn only. It needs one
GPU with 24 GB. On an L4 the run takes roughly two to four hours.

```
modal volume put jit-selector-data training/data/processed /data
modal run training/02_train.py --run-id run-001
```

No Modal account? The training function is plain Unsloth and TRL with no
Modal-specific logic inside, so the same steps run on any GPU. Install
unsloth, torch, transformers 4.51 or newer, trl, datasets, peft,
accelerate, bitsandbytes, and pyyaml, then:

1. Load `unsloth/Qwen3-8B` in 4 bit and attach LoRA with rank 16, alpha
   16, dropout 0, on the q, k, v, o, gate, up, and down projections.
2. Read `data/processed/train.jsonl` and `val.jsonl`, and apply the
   Qwen3 chat template to each `messages` list.
3. Train on the assistant turn only: learning rate 2e-4 with cosine
   decay, warmup 3 percent, 2 epochs, batch size 2 with gradient
   accumulation 4. Keep the checkpoint with the lowest validation loss.
4. Export the LoRA adapter and a merged 16-bit model.

Then serve the merged model behind any OpenAI compatible endpoint and
point the engine at it with `JIT_MODEL_URL` and `JIT_MODEL_NAME`, as
described in `docs/connect-a-model.md`.

To grade the result on the held-out files:

```
python3 -m training.03_evaluate --backend http://localhost:8000/v1 --split test
python3 -m training.03_evaluate --backend http://localhost:8000/v1 --split stress
```

The `--backend` flag takes any OpenAI compatible base URL. The default,
`zai`, is the CLI the original grading runs used.

## Building your own dataset

The same scripts build a fresh dataset from scratch. Generation is
deterministic from the seeds in `spec.py`, so two runs produce the same
examples. Real source material is fetched from public repositories, with
the license, URL, and hash of each file recorded in `data/raw/manifest.json`:

```
python3 -m training.01_prepare_data --fetch
```

Programmatic verification covers every example and must be clean before
anything else runs. The judge stages then score whole trajectories
through a real model backend. The judge costs API calls, so it runs in
resumable segments:

```
python3 -m training.pipeline.judge --max-calls 45
```

`run_pipeline.sh` ties the stages together:

```
bash training/run_pipeline.sh existing   # train on the included splits (default)
bash training/run_pipeline.sh all        # rebuild everything, then train
bash training/run_pipeline.sh data       # rebuild the dataset and stop
```

The rebuild overwrites the included splits, so copy them somewhere else
first if you want to keep both.

## What the model learns

Each example is one chat. The system message is the fixed selector prompt
from `model/prompt.py`. The user message is a real menu for a scripted
agent step, built by the actual compiler: item ids and one line
descriptions, the current task, recent events. The assistant answer is a
small JSON object: the ids this step needs, the ids to preload for the
next step, and a one line reason.

About 4 percent of the examples are negatives on purpose: empty targets,
privacy refusals, and out of scope requests. The model learns when to answer
"nothing". Train, validation, test, and stress are carved as whole
trajectories, with four industries and four toolsets held out of training
entirely, so the test and stress files measure generalization, not
memory. DATASET_CARD.md has the measured distributions.

## File layout

| file | what it is |
|---|---|
| config.yaml | every hyperparameter in one place |
| 01_prepare_data.py | source material to verified, judged, split data |
| 02_train.py | the QLoRA fine-tune |
| 03_evaluate.py | grades a backend on the test and stress files |
| 04_export_or_merge.py | merges the adapter into a serving checkpoint |
| run_pipeline.sh | ties the stages together |
| inference.py | manual smoke test of any backend |
| serve.py | serves the merged model on Modal with vLLM |
| spec.py, sources.py, generate.py | dataset generation from seeds |
| pipeline/ | the fetch, verify, judge, and split stages |
| format_chat.py, contam.py, audit_truncation.py | formatting and audits |
| eval.py, backtest.py | the grading engine and replay tool |
| make_card.py | writes DATASET_CARD.md from measured stats |
| RESEARCH.md | the decision record behind the choices |
| train.py | old name for 02_train.py, kept as a redirect |

## Serving

`serve.py` deploys the merged model on Modal behind vLLM. If you serve it
yourself instead, `docs/connect-a-model.md` has recipes for vLLM, Ollama,
LM Studio, llama.cpp, and hosted APIs. Prefix caching is worth turning
on: the system prompt is fixed, so every call reuses the same prefix.
