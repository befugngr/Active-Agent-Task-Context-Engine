# Research Record — Model Choice + Dataset Design (2026-11-14)

Every claim below was checked against a live source on 2026-11-14
(URLs given). Nothing is cited from memory alone.

## 1. Model choice: Qwen3-8B for THIS fine-tune — fact-checked verdict

**Task shape**: single-turn, strict-JSON context selection (read an
indexed catalog, output include/preload sets). Fine-tuned with SFT+QLoRA
on ~4.1k examples. Hard gates: precision -> 99%, model p99 -> 250 ms on
Modal vLLM.

### The contenders at ~8-9B open weights (Nov 2026), with numbers

| model | BFCL v4 overall | notes | license |
|---|---|---|---|
| Qwen3-8B (FC) | **42.57** (rank 39) — Non-live AST 87.58, Live AST 80.53 | single-turn structured calls = our task shape | Apache-2.0 |
| Qwen3-8B (Prompt) | 40.43 | | Apache-2.0 |
| Qwen3-14B (FC) | 41.03 | 8B BEATS 14B | Apache-2.0 |
| Qwen3-32B (FC) | 48.71 | 3.9x cost for +6.1 | Apache-2.0 |
| Qwen3.5-9B | **66.1** (Qwen's own v4 run) | the raw-capability leader <10B | Apache-2.0 |
| Nemotron-Nano-9B-v2 | BFCL v3 66.9 vs Qwen3-8B 66.3 (reasoning-on) | Mamba2 hybrid, "Improved using Qwen" (NVIDIA model card) | NVIDIA Open Model |
| ToolACE-2-8B (FC) | 42.44 — AST 87.1 / Live 77.42 | already tool-tuned; Llama-3.1-8B base | Apache-2.0 |
| xLAM-2-8b-fc-r (FC) | 46.68 | **cc-by-nc-4.0 — commercial use forbidden** | DISQUALIFIED |
| Falcon-H1R-7B | AA Index 16 (vs Qwen3.5-9B 32, Qwen3 ~17 band) | | various |

Sources: gorilla.cs.berkeley.edu/leaderboard.html (BFCL v4, updated
2026-04-12, fetched 2026-11-14); huggingface.co/Qwen/Qwen3.5-9B model
card; huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2 model card;
artificialanalysis.ai/articles/qwen3-5-small-models (2026-03-05).

### Why Qwen3-8B is the right base DESPITE Qwen3.5-9B's +23.5pp

Qwen3.5-9B is the stronger RAW model (BFCL-v4 66.1 vs 42.57; IFEval 91.5;
TAU2 79.1; AA calls it "the most intelligent model under 10B"). But four
facts break it for THIS fine-tune under the approved config:

1. **Unsloth: "QLoRA (4-bit) is NOT recommended for Qwen3.5 models"**
   (unsloth.ai/docs/models/qwen3.5/fine-tune, fetched 2026-11-14:
   "higher than normal quantization differences"). The approved plan IS
   SFT + QLoRA 4-bit. bf16 LoRA instead needs 22GB+ VRAM (L4-marginal),
   doubling training cost.
2. **Serving**: Qwen3.5 needs vLLM >= 0.17.0 with **prefix caching
   experimental on the Mamba/GDN cache** (recipes.vllm.ai/Qwen/Qwen3.5-27B,
   fetched 2026-11-14: "Prefix caching is experimental and runs in align
   mode for Mamba cache"). Our workload resends a long constant prefix
   (frozen system prompt + catalog) on every call — prefix caching is
   material to the 250 ms gate. Qwen3-8B on stable vLLM >= 0.8.4 has full
   prefix caching, and our H100+fp8 measurement (129 ms mean / 183 ms p95)
   already meets the gate.
3. **LoRA placement on GDN hybrids is research-grade**: only 1 of 4 blocks
   has attention; DeltaNet blocks carry different projections; "DeltaNet
   LoRA targeting was the hard part" (r/LocalLLaMA Qwen3.6 fine-tune
   thread); arXiv 2604.22127 studies placement on Qwen3.5-0.8B as an open
   question. The approved all-linear q/k/v/o/gate/up/down recipe maps
   directly onto Qwen3-8B's standard dense transformer.
4. **Our task is fine-tuned, not zero-shot**: the prompt-first loop
   measured the prompt-only ceiling at ~75% precision with a generic GLM;
   the fine-tune carries the model to target. On the single-turn AST
   categories (our shape), Qwen3-8B already leads the open ~8B class
   (87.58 / 80.53).

**Decision**: Qwen3-8B + the approved SFT/QLoRA config. **Plan B** (record,
not speculative): if the fine-tuned 8B misses the 99% precision gate,
retry with Qwen3.5-9B bf16 LoRA (Unsloth-supported) on vLLM >= 0.17.0 and
re-measure the latency gate with experimental prefix caching — that
switch is one config.yaml change + one measurement away, by design.

Checked and ruled out: Llama-3.1-8B (community tool-calling complaints;
BFCL v4 absent from the top-50), Llama-4 (no ~8B dense class), Gemma-3
(no 8B; 12B+ class), Phi-4 (14B), BitAgent-Bounty-8B (agentic 0, multi-
turn 1.51 on BFCL v4 — unusable for agents), GLM-4.6 (MIT but 355B-class
MoE — wrong class for the 250ms single-GPU gate).

## 2. Dataset size — evidence-backed band

- tensoria.fr LoRA/QLoRA guide (May 2026): "500 to 2,000 high-quality,
  diverse examples can produce measurable improvement on narrow tasks;
  5,000 to 20,000 well-curated examples" for broader behavior.
- Databricks LIMIT (Feb 2024, databricks.com/blog/limit-less-more-
  instruction-tuning): fine-tuning on "just a few thousand samples"
  improves performance — with dataset diversity as the critical detail.
- LIMA (arXiv:2305.05676): ~1,000 curated examples suffice for alignment
  when quality is extreme — quality >> quantity.
- LoRA paper guidance + Unsloth: LoRA excels on small-to-medium SFT sets
  (single-epoch passes over Tulu-3-scale blends).
- QLoRA paper (arXiv:2305.14314): with all-linear targeting, rank has
  little effect — supports r=16 at our scale.

**Decision**: train stream 4,107 examples (3,819 train + 288 val), test
374, stress 102. A narrow single-turn task in the low thousands with
maximal per-example verification — exactly the evidence-backed regime.
Real-material mix 49.8% (band 40-50%). Stage 1+2 verification: CLEAN on
all 4,583 examples.

## 3. Real data sources (all fetched, provenance in data/raw/manifest.json)

| source | what | license | split |
|---|---|---|---|
| modelcontextprotocol/servers (fetch, memory) | real MCP tool schemas | MIT | train |
| modelcontextprotocol/servers (git, filesystem) | real MCP tool schemas | MIT | train / test |
| sierra-research/tau2-bench retail | real customer-ops tool schemas | MIT | train |
| sierra-research/tau2-bench airline, telecom | held-out real tool schemas | MIT | test only |
| x1xhlol collection — Lovable Agent Tools.json | 26 real published tool schemas | GPLv3 collection | train |
| x1xhlol — Devin AI + Lovable prompts | [P]-block personas | GPLv3 collection | train |
| x1xhlol — Windsurf prompt | [P]-block personas | GPLv3 collection | test only |
| redis/redis + python/cpython issue trackers | 32 real error reports | public content | split by repo |

Deliberate skips (recorded): mcp_everything (its own README: "not
intended to be a useful server" — a protocol test server, low-signal);
Composio (20k+ tools but platform-auth-gated, schemas not openly
fetchable as raw data; documented as a future enrichment path);
ToolBench/API-Bank (older single-turn call-generation datasets — our task
is selection, not argument synthesis; the schemas we need are covered by
MCP + tau2 + Lovable).

## 4. Verification pipeline (built, measured)

- Stage 1+2 (programmatic, 100% coverage): 4,583/4,583 examples CLEAN —
  schema/execution validation + grounding audit (every real:* tool name
  and summary re-derived from the raw source files; synthetic rows may
  not carry real tool names).
- Stage 3+4 (LLM-as-judge, real backend, one call per trajectory):
  resumable, conservative (unparseable => reject), infrastructure
  failures NEVER recorded as data rejections (unit-tested). Coverage is
  reported as measured — see judge_report.json for the current number;
  the training gate requires fully_verified before any GPU spend.
- The judge already earned its keep during the build: it rejected an
  airline trajectory step that was not justified by prior context
  (template fixed, dataset regenerated, checkpoint restarted) and the
  first-pass rejections exposed under-justified multi-step intents
  (fixed with mission-level intents + step-task metadata for judging).

## 5. Script layout (the user-specified contract)

```
training/
  config.yaml              central config (no hardcoded hyperparameters)
  01_prepare_data.py       fetch -> generate -> verify -> judge -> split
                           -> format -> contam -> truncation -> card
  02_train.py              Modal + Unsloth QLoRA trainer (double-gated)
  03_evaluate.py           checkpoint grading on test/stress
  04_export_or_merge.py    LoRA merge -> merged-16bit (+ optional GGUF)
  inference.py             manual smoke test of any backend
  run_pipeline.sh          master runner (01 -> judge-gate -> 02 -> 04 -> 03)
  train.py                 deprecated shim -> 02_train (no logic drift)
  pipeline/                fetch_sources / verify / judge / splits
  data/raw/                untouched fetched material + manifest
  data/processed/          examples/ + train/val/test/stress_eval.jsonl
                           + verify_report.json + judge_report.json
```

Splits follow the 80-90/5-10/5-10 contract: train 3,819 / val 288 (7.0%,
whole trajectories only) / test 374 (held-out industries + held-out real
toolsets, never seen in training) / stress 102.
