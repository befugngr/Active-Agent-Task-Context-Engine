# Connecting a model

The engine uses a model for exactly one job: reading the menu of item ids and
one line descriptions, and returning which ids the current step needs, plus a
guess for the next step. The model never sees full documents. You can run
with no model at all, with any OpenAI compatible endpoint, or with your own
fine-tuned model. The original build used a fine-tuned Qwen3 8B.

## The three modes

### 1. No model

Set nothing. The engine uses its keyword picker, which matches the step text
against item descriptions. Fully deterministic, zero calls, zero keys.
`examples/quickstart.py` runs this way.

### 2. Any OpenAI compatible endpoint

Set these environment variables:

```
JIT_MODEL_URL     base URL of the endpoint, for example http://localhost:11434/v1
JIT_MODEL_NAME    the model name the endpoint expects, for example qwen3:8b
JIT_MODEL_KEY     optional, only if your endpoint needs a bearer key
```

The engine reads them at startup and does the rest. One call looks like
`POST /v1/chat/completions` with the system prompt and the menu, temperature
0, and a JSON answer. Recipes for common endpoints:

**vLLM** (what the original build used):

```
vllm serve <model path> --max-model-len 8192 --enable-prefix-caching
export JIT_MODEL_URL=http://localhost:8000/v1
export JIT_MODEL_NAME=<served model name>
```

**Ollama**:

```
ollama serve
ollama pull qwen3:8b
export JIT_MODEL_URL=http://localhost:11434/v1
export JIT_MODEL_NAME=qwen3:8b
```

**LM Studio**: start the server in the app (default port 1234), then:

```
export JIT_MODEL_URL=http://localhost:1234/v1
export JIT_MODEL_NAME=<your loaded model>
```

**llama.cpp server**:

```
llama-server -m <gguf file> --port 8080
export JIT_MODEL_URL=http://localhost:8080/v1
export JIT_MODEL_NAME=<served model name>
```

**Hosted APIs** (OpenAI, Mistral, Together, DeepInfra, and others): set the
URL to the provider base URL, the model name they document, and your key in
`JIT_MODEL_KEY`. Note that a round trip to a hosted API adds latency to every
cold step; the warm guess mechanism in the engine covers most steps if the
latency bothers you.

### 3. Your own fine-tuned model

Serve it behind any OpenAI compatible endpoint (vLLM is a good fit for small
fine-tunes) and point `JIT_MODEL_URL` at it. The training pipeline is in
`training/`, and the dataset used for the original fine-tune is included
in `training/data/processed/`, so you can train the same model yourself.
`training/README.md` walks through the whole thing.

## What the model sees, exactly

- A fixed system prompt that explains the job and the output format. It ships
  in `model/prompt.py`.
- A user prompt with the menu (id, type, one line description per item), the
  current task, and recent events.
- It returns JSON: the ids to include this step, the ids to include next step,
  and a one line reason. Output is capped at a few hundred tokens.

## What happens when the model fails

Timeouts, HTTP errors, rate limits, or output that does not parse: the engine
stops retrying, uses the keyword picker for that step, and counts the failure
in its stats. Your agent does not stop, and no placeholder content is ever
invented. Swap models any time by changing the environment variables. Nothing
else in the system depends on which model you use.

## The optional second tier

`model/router_config.example.json` describes a second, cheaper model slot
used by the router tier in `engine/`. It is off unless you copy it to
`model/router_config.json` and fill it in, and it needs
`pip install requests`. Most setups never need it.
