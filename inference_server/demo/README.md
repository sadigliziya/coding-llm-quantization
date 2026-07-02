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

## The API, in short

- `GET /health` — returns `{"status": "loading" | "ready", ...}`.
- `POST /generate` — body:

  ```json
  {
    "prompt": "In one sentence, what is a large language model?",
    "generation_params": { "max_new_tokens": 128, "temperature": 0.7 }
  }
  ```

  `max_new_tokens` is required; `temperature`, `top_p`, and `top_k` are
  optional. The response contains the fixed server `configuration`, the
  `conversation` (a list of `{role, content}` turns ending with the assistant's
  reply), and `performance` metrics.
