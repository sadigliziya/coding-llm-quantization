# Inference server test suite

Black-box tests that launch the server as a subprocess (`python -m
inference_server ...`), wait for the model to load, and fire HTTP requests at it.

## What it does

- Starts **one** server for the whole session on a free localhost port, running
  `HuggingFaceTB/SmolLM2-135M-Instruct` on **CPU** in **float32** (float16 can't
  generate on CPU).
- Polls `/health` until the model reports `ready` before running any test, and
  fails loudly (with the server log) if the process dies or never comes up.

## Coverage

- **Health:** `/health` reports `ready` with the right `model_id`.
- **Valid `/generate`:** well-formed conversation + performance metrics; the
  `max_new_tokens` budget is respected (incl. the `=1` boundary); `temperature=0`
  is deterministic; optional sampling params are accepted; concurrent requests
  are serialized by the generation lock and all succeed; the server stays up
  after a bad request.
- **Readiness window:** before the model finishes loading, `/health` reports
  `loading` and `/generate` returns **503** (best-effort — skips if the small
  model loads before the window can be observed).
- **Invalid requests (→ 400):** missing/blank prompt, missing/zero/negative/
  wrong-type `max_new_tokens`, out-of-range `temperature`/`top_p`/`top_k`,
  unknown fields, malformed JSON, unknown route (404), wrong method (405).

## Running

```bash
pip install -r requirements.txt   # plus a working torch (run from the repo root)
cd inference_server && pytest      # discovers this tests/ folder
```

Running `pytest` from the repo root works too — it will still discover this
folder.

First run downloads the model from the Hugging Face hub. Tune the timeouts via
`INFERENCE_SERVER_STARTUP_TIMEOUT` / `INFERENCE_SERVER_REQUEST_TIMEOUT` (seconds).
