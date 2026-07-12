# Inference server test suite

Two kinds of tests:

- **Black-box** (`test_inference_server.py`) — launch the server as a subprocess
  (`python -m inference_server ...`), wait for the model to load, and fire HTTP
  requests at it. Described below.
- **Unit** (`test_agent_tools.py`) — import the package directly and exercise
  the agent-tools layer with **no model**: the tool registry, the
  `execute_python` / `execute_cpp` tools, `--tools` config wiring, the tool-call
  parser, and the agent loop (driven with a scripted per-turn output). Fast
  (<2s) and deterministic. The `execute_cpp` cases that actually compile are
  skipped automatically when no C++ compiler (`g++`/`clang++`) is on `PATH`.

## What it does

- Starts server(s) for the whole session on free localhost ports, running
  `Qwen/Qwen2.5-1.5B-Instruct` on **CPU** in **bfloat16** (float16 can't
  generate on CPU; bfloat16 can and halves memory). Qwen2.5 emits the
  `<tool_call>{...}</tool_call>` syntax the server parses, so the agent loop can
  be exercised for real. A second server, launched with `--tools`, backs the
  agent-loop tests.
- Polls `/health` until the model reports `ready` before running any test, and
  fails loudly (with the server log) if the process dies or never comes up.

## Coverage

- **Health:** `/health` reports `ready` with the right `model_id`.
- **Valid `/generate`:** well-formed conversation + performance metrics; the
  `max_new_tokens` budget is respected (incl. the `=1` boundary); `temperature=0`
  is deterministic; optional sampling params are accepted; concurrent requests
  are serialized by the generation lock and all succeed; the server stays up
  after a bad request.
- **Agent tools (`--tools`):** the enabled tools are echoed in `configuration`;
  a real round-trip where the model calls `execute_python`, the server runs it,
  and the tool output (`42`) lands in the conversation; the response stays
  well-formed with consistent `model_calls`/`tool_calls` metrics; a tool-enabled
  server still rejects bad input and stays up.
- **Readiness window:** before the model finishes loading, `/health` reports
  `loading` and `/generate` returns **503** (best-effort — skips if the model
  loads before the window can be observed).
- **Invalid requests (→ 400):** missing/blank prompt, missing/zero/negative/
  wrong-type `max_new_tokens`, out-of-range `temperature`/`top_p`/`top_k`,
  unknown fields, malformed JSON, unknown route (404), wrong method (405).

The above are black-box (`test_inference_server.py`). `test_agent_tools.py`
additionally unit-tests the tool layer, config validation, the tool-call
parser, and the agent loop with **no model** — fast and deterministic.

## Running

```bash
pip install -r requirements.txt   # plus a working torch (run from the repo root)
cd inference_server && pytest      # discovers this tests/ folder
```

Running `pytest` from the repo root works too — it will still discover this
folder.

First run downloads the model from the Hugging Face hub. Tune the timeouts via
`INFERENCE_SERVER_STARTUP_TIMEOUT` / `INFERENCE_SERVER_REQUEST_TIMEOUT` (seconds).
