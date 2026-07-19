#!/usr/bin/env bash
#
# Smoke test: does Qwen3-Coder-30B-A3B load in 4-bit and run a multi-turn
# agentic request on the current box?
#
# The model is a 30.5B-param MoE with only ~3.3B active per token, so it is
# fast to run but its *weights* are still 30B. In 4-bit it is ~17-18 GB, which
# does NOT fit one 16 GB card, so this targets 2xT4 (32 GB) with --device-map
# auto (which shards the layers across both GPUs). 4-bit multi-GPU is the safe
# path; 8-bit multi-GPU silently returns gibberish, so never use --quantization
# 8bit with --device-map auto.
#
# Weights are read from a locally attached Kaggle model input (no download);
# from_pretrained accepts that directory path as --model-id directly. HF is put
# in offline mode below so nothing reaches out to the Hub.
#
# Heads-up on time: bitsandbytes quantizes at load, so the FULL bf16 checkpoint
# (~61 GB) is read from disk and quantized in memory. No download, but the
# read + quantize still takes a while; hence the generous timeout.
#
# Overridable via env: MODEL_ID, PORT, READY_TIMEOUT, SKIP_INSTALL

set -euo pipefail

# Install the server's Python deps (transformers, accelerate, bitsandbytes, ...)
# into the running kernel. Resolve requirements.txt relative to this script so
# it works regardless of the current directory. Set SKIP_INSTALL=1 to skip on
# reruns where the env is already set up. NOTE: pip needs network access — a
# Kaggle notebook with internet disabled will fail here; enable it for the
# install, or pre-install the deps and rerun with SKIP_INSTALL=1.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -z "${SKIP_INSTALL:-}" ]; then
  echo ">> Installing requirements from $SCRIPT_DIR/requirements.txt"
  pip install -q -r "$SCRIPT_DIR/requirements.txt"
fi

# Attached Kaggle model input (the dir holding config.json / *.safetensors).
MODEL_ID="${MODEL_ID:-/kaggle/input/models/qwen-lm/qwen3-coder/transformers/30b-a3b-instruct/1}"
HOST="127.0.0.1"
PORT="${PORT:-8000}"
BASE="http://${HOST}:${PORT}"
# No download — weights load from the attached input. Still allow time for the
# from-disk read + in-memory 4-bit quantization of a 61 GB checkpoint.
READY_TIMEOUT="${READY_TIMEOUT:-1800}"
# Log to a PERSISTENT location. On Kaggle only /kaggle/working survives the
# session, and /tmp (mktemp's default) is wiped on stop — so a failed load
# would leave no trace to debug. Prefer /kaggle/working when present.
if [ -z "${LOG:-}" ]; then
  if [ -d /kaggle/working ]; then
    LOG="/kaggle/working/infserver.log"
  else
    LOG="$(mktemp -t infserver.XXXXXX)"
  fi
fi

# Cut off the Hugging Face Hub: load only from the local attached weights and
# never attempt a network fetch (Kaggle notebooks often run without internet).
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Show the visible GPUs up front. A 4-bit 30B is ~17-18 GB, so it needs >16 GB
# of GPU RAM — i.e. 2xT4 (32 GB), not a single 16 GB card. If only one GPU shows
# here, device-map auto will try to offload to CPU/disk and bitsandbytes 4-bit
# will refuse with "Some modules are dispatched on the CPU or the disk".
if command -v nvidia-smi >/dev/null 2>&1; then
  echo ">> Visible GPUs:"
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | sed 's/^/     /'
else
  echo ">> WARNING: nvidia-smi not found — no GPU visible? This needs CUDA."
fi

echo ">> Launching $MODEL_ID (4-bit, --device-map auto, HF offline) on $BASE"
echo ">> Server log: $LOG"
python -m inference_server \
  --model-id "$MODEL_ID" \
  --dtype float16 \
  --quantization 4bit \
  --device-map auto \
  --tools execute_python \
  --tool-format qwen3_coder \
  --host "$HOST" --port "$PORT" \
  >"$LOG" 2>&1 &
SERVER_PID=$!

cleanup() {
  echo ">> Stopping server (pid $SERVER_PID)"
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT

# Wait for readiness. A failed load (e.g. CUDA OOM, out-of-disk during download)
# does NOT crash the process — the server stays up reporting "loading" — so on
# timeout we dump the log so the failure reason is visible.
echo ">> Waiting for model to load (timeout ${READY_TIMEOUT}s)"
deadline=$(( $(date +%s) + READY_TIMEOUT ))
until curl -sf "$BASE/health" 2>/dev/null | grep -q '"status": *"ready"'; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "!! Server process exited before becoming ready. Log:"; cat "$LOG"; exit 1
  fi
  # The loader runs in a daemon thread: if load() throws, the thread logs the
  # traceback and dies but the process stays up reporting "loading" forever
  # (see app.py _load). Catch that here so we fail fast with the traceback
  # instead of waiting out the full timeout.
  if grep -q "Model failed to load" "$LOG" 2>/dev/null; then
    echo "!! Model load failed. Log:"; cat "$LOG"; exit 1
  fi
  if [ "$(date +%s)" -ge "$deadline" ]; then
    echo "!! Timed out. Last 40 log lines:"; tail -n 40 "$LOG"; exit 1
  fi
  # Show the last log line instead of blind dots, so a stuck load is
  # distinguishable from a progressing one (e.g. shard N/16 advancing).
  printf '\r   %-100.100s' "$(tail -n 1 "$LOG" 2>/dev/null)"
  sleep 5
done
echo; echo ">> ready."

# A task that forces the model to run code and react to its output: write a
# function, test it on three inputs, fix if wrong, then answer. Greedy decoding
# (temperature 0) so the run is deterministic.
PROMPT="$(cat <<'EOF'
Write a Python function nth_prime(n) that returns the n-th prime number,
1-indexed so nth_prime(1) == 2. Then VERIFY it using the execute_python tool:
run it on n=1, n=5, and n=10 and check the outputs are 2, 11, and 29. If any
result is wrong, fix the function and test it again. Only once all three checks
pass, reply with the final function.
EOF
)"
SYSTEM_PROMPT="You are a coding agent. Before giving a final answer you must use the execute_python tool to actually run the code and inspect its real output; never claim a result you have not executed."

# Build the request body with python3 so the multi-line prompt is escaped safely.
BODY="$(python3 -c 'import json,sys; print(json.dumps({
  "prompt": sys.argv[1],
  "system_prompt": sys.argv[2],
  "generation_params": {"max_new_tokens": 512, "temperature": 0}
}))' "$PROMPT" "$SYSTEM_PROMPT")"

echo ">> Sending agentic request..."
RESP="$(curl -sf -X POST "$BASE/generate" \
  -H 'Content-Type: application/json' -d "$BODY")"

echo ">> Response:"
# printf, not echo: the JSON contains \n-escaped strings that echo would mangle.
printf '%s' "$RESP" | python3 -c '
import json, sys
r = json.load(sys.stdin)
conv, perf = r["conversation"], r["performance"]
tps = perf.get("tokens_per_second") or 0.0
print("  turns=%d  model_calls=%s  tool_calls=%s  tokens=%s  tok/s=%.1f" % (
    len(conv), perf.get("model_calls"), perf.get("tool_calls"),
    perf.get("output_tokens"), tps))
print("  " + "-" * 60)
for m in conv:
    role = m["role"]
    content = m.get("content", "")
    calls = m.get("tool_calls")
    if calls:
        names = ", ".join(c["function"]["name"] for c in calls)
        print("  [%s -> %s] %s" % (role, names, content[:300]))
    else:
        print("  [%s] %s" % (role, content[:600]))
'

# A real multi-turn run has tool_calls >= 1 (and model_calls >= 2). Flag the
# degenerate single-turn case, which for Qwen3-Coder usually means the emitted
# XML didn't match the parser (check --tool-format qwen3_coder) or the model
# just answered directly without running code.
TOOL_CALLS="$(printf '%s' "$RESP" | python3 -c 'import json,sys; print(json.load(sys.stdin)["performance"].get("tool_calls", 0))')"
if [ "$TOOL_CALLS" -ge 1 ]; then
  echo ">> OK: 30B 4-bit loaded and the agent loop ran $TOOL_CALLS tool call(s)."
else
  echo ">> NOTE: model loaded and answered but made no tool calls (single turn)."
  echo "   Check that its XML tool calls matched --tool-format qwen3_coder"
  echo "   (inspect $LOG for the raw output)."
fi
