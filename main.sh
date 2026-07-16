#!/bin/bash

# Install dependencies. The GPTQ runtime stack must go in this exact ORDER (it is
# NOT in requirements.txt for that reason — see the note there):
#   1. server / dev deps (Kaggle already has torch/transformers/accelerate);
#   2. gptqmodel + optimum — pulls the latest gptqmodel, which matches the
#      current transformers (an older one, forced by co-resolving the numpy pin,
#      imports `no_init_weights` that newer transformers removed -> ImportError);
#   3. numpy<2.1, force-reinstalled LAST so it wins over gptqmodel's numpy>=2.1.
# This mirrors the working Kaggle example.
pip install -r requirements.txt
pip install gptqmodel optimum
pip install "numpy<2.1" --force-reinstall

# The model to serve is the first CLI argument, so the Kaggle notebook can hand
# in the input path, e.g.:
#   bash main.sh /kaggle/input/models/qwen-lm/qwen2.5-coder/transformers/7b-instruct-gptq-int4/1
# A passed model uses the server's GPU defaults (--device cuda, --device-map
# auto, --dtype auto), which is what the Kaggle inputs (fp and GPTQ) need; the
# server auto-detects GPTQ 4/8-bit from the path. With no argument we fall back
# to a small model on CPU — the original local demo, which needs no GPU.
if [ -n "$1" ]; then
    MODEL_ID="$1"
    PLACEMENT_ARGS=()
else
    MODEL_ID="Qwen/Qwen2.5-1.5B-Instruct"
    PLACEMENT_ARGS=(--device cpu --device-map single --dtype bfloat16)
fi

# Server logs go to a file rather than /dev/null: a slow or failed model load
# used to time out silently with nothing to look at. The log lives in Kaggle's
# persistent working dir so it can be tailed live (in another cell) during the
# run and exported afterwards; off-Kaggle we fall back to the repo root.
LOG_DIR="${INFERENCE_SERVER_LOG_DIR:-/kaggle/working}"
mkdir -p "$LOG_DIR" 2>/dev/null || LOG_DIR="."
LOG_FILE="$LOG_DIR/inference_server.log"
echo "Inference server logs -> $LOG_FILE"
echo "  (watch the load live from another cell with:  tail -f $LOG_FILE )"

python -m inference_server \
    --model-id "$MODEL_ID" \
    "${PLACEMENT_ARGS[@]}" \
    --tools execute_python \
    >"$LOG_FILE" 2>&1 &
pid_server=$!

# Is the server *process* still running? A crashed-but-unreaped child lingers as
# a zombie that `kill -0` still reports as alive, so gate on the process state
# and treat Z (zombie/defunct) as dead.
server_alive() {
    local state
    state=$(ps -o state= -p "$pid_server" 2>/dev/null | tr -d ' ')
    [ -n "$state" ] && [ "${state:0:1}" != "Z" ]
}

# Wait for the server to be ready before running any experiment. The model
# loads in a background thread inside the server, so a load failure leaves the
# process up with /health stuck on "loading" — a naive wait would then hang for
# the whole timeout. Catch the failure early instead: the loader logs "Model
# failed to load" on any load exception, and a hard crash kills the process.
# Either way we stop now and surface the log rather than hanging.
BASE_URL="http://${INFERENCE_SERVER_HOST:-127.0.0.1}:${INFERENCE_SERVER_PORT:-8000}"
READY_TIMEOUT="${INFERENCE_SERVER_READY_TIMEOUT:-600}"

echo "Waiting for the inference server to become ready at $BASE_URL ..."
ready=0
load_failed=0
deadline=$(( $(date +%s) + READY_TIMEOUT ))
while [ "$(date +%s)" -lt "$deadline" ]; do
    # Bail out early on a crashed or failed load instead of waiting out the timeout.
    if grep -q "Model failed to load" "$LOG_FILE" 2>/dev/null || ! server_alive; then
        load_failed=1
        break
    fi
    if curl -sf "$BASE_URL/health" 2>/dev/null | grep -q '"status"[[:space:]]*:[[:space:]]*"ready"'; then
        ready=1
        break
    fi
    sleep 2
done

if [ "$ready" -ne 1 ]; then
    if [ "$load_failed" -eq 1 ]; then
        echo "ERROR: the inference server failed to load '$MODEL_ID' (see the log below)."
    else
        echo "ERROR: the inference server did not become ready within ${READY_TIMEOUT}s (see the log below)."
    fi
    echo "--- last 80 lines of $LOG_FILE ---"
    tail -n 80 "$LOG_FILE"
    kill "$pid_server" 2>/dev/null
    exit 1
fi

echo "Model ready at $BASE_URL — starting experiments."

# ---------------------------------------------------------------------------
# EXPERIMENTS HERE
#
# The server is up and ready at $BASE_URL. Add the commands that run your
# experiments against it below. Each experiment should talk to the server over
# HTTP (POST $BASE_URL/generate) — see inference_server/demo/agent_demo_client.py
# for a reference client.
#
# Keep track of the exit status if you want the script (and the Kaggle cell) to
# fail when an experiment fails, e.g.:
#
#   python experiments/my_experiment.py --base-url "$BASE_URL"
#   experiment_rc=$?
#   
#   Also handle the dependency installation here 
# TODO: add your experiment scripts here.
experiment_rc=0

# ---------------------------------------------------------------------------

# Clean up: stop the server now that the experiments are done.
echo "Experiments finished — shutting down the inference server."
kill "$pid_server" 2>/dev/null
wait "$pid_server" 2>/dev/null
exit "$experiment_rc"
