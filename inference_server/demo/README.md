# Inference server demo

A minimal, CPU-only walkthrough of running the inference server and sending it a
request from Python. It uses the small
[`HuggingFaceTB/SmolLM2-135M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
model so it downloads quickly and runs on a laptop without a GPU.

## 1. Install dependencies

Install the server dependencies (from the repository root) and the demo
client's dependency (`requests`):

```bash
pip install -r requirements.txt
pip install -r inference_server/demo/requirements.txt
```

## 2. Start the server (on CPU)

```bash
python -m inference_server \
    --model-id HuggingFaceTB/SmolLM2-135M-Instruct \
    --device cpu \
    --dtype float32
```

Notes:

- `--device cpu` runs without a GPU.
- `--dtype float32` is required on CPU — the default `float16` is a GPU dtype
  and is slow/unsupported on CPU.
- The server binds to `http://127.0.0.1:8000` by default and loads the model in
  the background. It's ready once `GET /health` reports `"status": "ready"`
  (the first run also downloads the model weights).

## 3. Send a request

In a second terminal, run the demo client:

```bash
python inference_server/demo/demo_client.py
```

It waits for the model to finish loading, sends one prompt, and prints the
reply along with basic performance metrics.

## Agentic behaviour (CPU, Qwen2.5-1.5B)

Launch the server with `--tools` and the model can **call tools** during
generation instead of just producing text. Tool names must match entries in
[`agent_tools.py`](../agent_tools.py). Two are available:

- `execute_python` — runs a Python snippet in a separate process and returns its
  output.
- `check_python_syntax` — checks whether a snippet is syntactically valid
  *without running it* (safe, no side effects).

Pass one or more, space-separated: `--tools execute_python check_python_syntax`.

SmolLM2-135M (above) is too small to emit tool calls — its chat template even
drops the tool definitions. A small model that *does* tool-call on CPU is
[`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct),
whose template emits the `<tool_call>{...}</tool_call>` syntax the server parses.
It's ~3 GB to download and a few seconds per generation on CPU.

Start it with the tool enabled (`bfloat16` — `float16` can't generate on CPU):

```bash
python -m inference_server \
    --model-id Qwen/Qwen2.5-1.5B-Instruct \
    --device cpu \
    --dtype bfloat16 \
    --tools execute_python
```

Then, in a second terminal, run the agent demo client:

```bash
python inference_server/demo/agent_demo_client.py
```

It asks a question the model answers by writing and running a real program, and
prints the full trace — the model's tool call, the tool's output, and the final
answer:

```
--- conversation ---
[user] Use the execute_python tool to count how many prime numbers are below 100 ...
[assistant → tool call] execute_python({'code': 'def is_prime(n): ...\nprint(count)'})
[tool: execute_python] 25
[assistant] There are 25 prime numbers below 100.

Performance: 2 model call(s), 1 tool call(s), 110 tokens in 22.62s (4.9 tok/s)
```

When tools are enabled, `/generate` runs an **agent loop**: the model may emit a
tool call, the server executes it, feeds the output back, and lets the model
continue — repeating until the model answers without a tool call (bounded by
`--max-tool-iterations`, default 5). Every step is recorded in the returned
`conversation` (see below). With no `--tools`, generation is a single plain turn,
exactly as in the quickstart above.

Two related flags let you adapt the loop to other models:

- `--max-tool-iterations N` — cap on tool-using rounds before a final tool-free
  answer is forced.
- `--tool-call-pattern REGEX` — the syntax this model uses to emit a tool call
  (one capture group = the tool-call JSON). The default matches Qwen/Hermes;
  override it for a model with different tool-call markers.

## The API, in short

- `GET /health` — returns `{"status": "loading" | "ready", ...}`.
- `POST /generate` — body:

  ```json
  {
    "prompt": "In one sentence, what is a large language model?",
    "system_prompt": "You are a helpful assistant.",
    "generation_params": { "max_new_tokens": 128, "temperature": 0.7 }
  }
  ```

  `max_new_tokens` is required; `temperature`, `top_p`, and `top_k` are
  optional. `system_prompt` is optional: when supplied it seeds a `system` turn
  ahead of the user prompt (it must not be blank); when omitted, any system
  prompt comes only from the model's own chat template. The response contains
  the fixed server `configuration` (including
  the enabled `tools`), the `conversation`, and `performance` metrics.

  The `conversation` is a chat-format list of turns ending with the assistant's
  reply. In an agent run it also contains the intermediate steps:

  - an assistant turn requesting a tool carries a `tool_calls` list (and may
    have empty `content`);
  - a `{"role": "tool", "name": ..., "content": ...}` turn carries that tool's
    output.

  `performance` additionally reports `model_calls` (how many generations ran)
  and `tool_calls` (how many tool invocations happened).
