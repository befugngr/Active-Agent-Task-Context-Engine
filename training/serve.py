"""Modal vLLM server for the fine-tuned 8B selector (OpenAI-compatible).

Serving the selector from a local endpoint is what keeps the selection
call fast: a round trip to a hosted API measured 18 seconds at the
99th percentile, a local model answers in well under a second. Deploy
AFTER 02_train.py has written /weights/<run_id>/merged-16bit:

    modal deploy training/serve.py

Modal prints the endpoint URL at deploy. The backend then runs against
it with the env the engine already reads (model/client.py):

    JIT_MODEL_URL=<the deployed URL>
    JIT_MODEL_KEY=<the VLLM_API_KEY stored in the modal secret>
    JIT_MODEL_NAME=jit-selector-8b

Auth: the endpoint is Modal-public (unauthenticated=True) and vLLM's
--api-key IS the authentication — the client already sends
"Authorization: Bearer <JIT_MODEL_KEY>", the exact header vLLM checks.

MEASURED sizing (scripts/latency_math.py over all 4,273 dataset rows:
prompt mean 1064 / p95 1356 tokens; output mean 38.5 / p95 54.5 tokens;
decode is DRAM-bandwidth bound: weights-GB / bandwidth):

    GPU             warm mean   warm p95   $/hr (modal.com/pricing)
    H100 BF16          258ms      366ms      3.95
    H100 FP8           129ms      183ms      3.95   <- meets 250ms
    A100-80GB          467ms      662ms      2.50
    A100-40GB          581ms      824ms      2.10
    A10               1495ms     2119ms      1.10
    L4                2816ms     3990ms      0.80

The 250ms model-selection gate therefore requires H100 with FP8 weights:
vLLM's --quantization fp8 quantizes the BF16 merged checkpoint at load
(no separate quantization step, no accuracy cliff of 4-bit serving).
H100 BF16 sits at the edge (mean passes, p95 does not); A100/A10/L4
cannot meet 250ms for an 8B — bandwidth physics, not tuning. Cost at
H100: $0.00027 per 250ms call; a warm replica is $3.95/hr. Most steps
never pay this at all — the engine's preload fast path serves predicted
steps with 0ms on the critical path (engine/preload.py); this endpoint
is the cold path.

APIs verified against live Modal documentation on 2026-11-13:
  - @app.server(image=, gpu=, port=, secrets=, volumes=,
    scaledown_window=, startup_timeout=, target_concurrency=,
    unauthenticated=) — modal.com/docs/reference/modal.App
  - the vLLM subprocess pattern (@modal.enter starts `vllm serve`,
    @modal.exit terminates it) — modal.com/docs/examples/llm_inference
  - vLLM needs >=0.8.4 for Qwen3 (Qwen3 model card)
"""
from __future__ import annotations

import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm>=0.8.4")   # Qwen3 support (model card requirement)
)

weights_vol = modal.Volume.from_name("jit-selector-weights",
                                     create_if_missing=True)

app = modal.App("jit-selector-serve", image=image)

MINUTES = 60
VLLM_PORT = 8000
MODEL_DIR = "/weights/run-001/merged-16bit"   # 02_train.py's merged export
SERVED_NAME = "jit-selector-8b"               # = ModelClient's default


@app.server(
    gpu="H100",                      # measured above: the only GPU class
                                     # that meets the 250ms gate
    port=VLLM_PORT,
    volumes={"/weights": weights_vol},
    # the secret holds VLLM_API_KEY — set it once with:
    #   modal secret create jit-model-key VLLM_API_KEY=<random string>
    secrets=[modal.Secret.from_name("jit-model-key")],
    scaledown_window=15 * MINUTES,   # stay warm between agent runs
    startup_timeout=10 * MINUTES,    # weights load + CUDA graph capture
    target_concurrency=32,
    unauthenticated=True,            # endpoint public; vLLM key = the auth
)
class SelectorServer:
    @modal.enter()
    def start(self) -> None:
        import os
        import subprocess

        cmd = [
            "vllm", "serve", MODEL_DIR,
            "--served-model-name", SERVED_NAME,
            "--host", "0.0.0.0",
            "--port", str(VLLM_PORT),
            "--max-model-len", "8192",        # = training MAX_SEQ_LENGTH
            "--gpu-memory-utilization", "0.9",
            "--enable-prefix-caching",        # frozen system prompt = hits
            "--dtype", "bfloat16",
            "--quantization", "fp8",          # 250ms gate needs FP8 decode
            "--api-key", os.environ["VLLM_API_KEY"],
        ]
        print(*cmd)
        self.process = subprocess.Popen(cmd)

    @modal.exit()
    def stop(self) -> None:
        self.process.terminate()


@app.local_entrypoint()
def smoke(url: str, api_key: str = "") -> None:
    """Transport smoke against the deployed server: health poll, then ONE
    timed selection call through the REAL ModelClient (auth, JSON mode,
    thinking-off, measured latency). Selection QUALITY on the held-out
    eval split is training/eval.py's job — this is not that.

    modal run training/serve.py::smoke --url <deployed-url> --api-key ...
    """
    import sys
    import time
    from pathlib import Path

    import httpx

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from model.client import ModelClient   # the real request path
    from model.prompt import build_user_prompt

    deadline = time.time() + 10 * MINUTES
    with httpx.Client(base_url=url, timeout=30.0) as http:
        while time.time() < deadline:
            try:
                if http.get("/health").status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(2.0)   # 503/timeouts = replica still starting
        else:
            raise SystemExit("server never became healthy")

    user_prompt = build_user_prompt({
        "step_number": 1,
        "user_message": "Read the config file and summarize the flags.",
        "last_action_outcome": None,
        "developer_overrides": {},
        "catalog": "[T1] read_file: read a file from disk\n"
                   "[T2] summarize: summarize text",
    })
    mc = ModelClient(base_url=url, api_key=api_key or None,
                     model=SERVED_NAME, timeout_s=5.0)
    sel = mc.select(user_prompt, {"T1", "T2"})
    lat = mc.stats["latency_ms"]
    print(f"smoke: parse_ok={sel.parse_ok} include={sel.include} "
          f"preload_next={sel.preload_next} latency_ms={lat}")
    assert sel.parse_ok, "model did not return valid selection JSON"
    assert lat and lat[0] < 1000.0, \
        f"cold-path latency {lat[0]:.0f}ms — investigate before measuring"
