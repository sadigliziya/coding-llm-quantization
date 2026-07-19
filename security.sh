#!/bin/bash

# Install order matters for GPTQ stack (not in requirements.txt intentionally):
#   1. requirements.txt deps
#   2. gptqmodel + optimum (latest, matches current transformers)
#   3. numpy<2.1 force-reinstalled last so it wins over gptqmodel's numpy>=2.1
pip install -r requirements.txt
pip install gptqmodel optimum
pip install "numpy<2.1" --force-reinstall

# cppcheck is a system package, can't go in requirements.txt.
# bandit/semgrep/flawfinder/dlint/flake8 are already in requirements.txt.
apt-get install -y cppcheck

# CONFIGURATION
RUN_ITERATIVE="${RUN_ITERATIVE:-true}"
RUN_AGENT="${RUN_AGENT:-true}"

# First CLI arg = model path 
# No arg = small CPU fallback for local demo.
if [ -n "$1" ]; then
    MODEL_ID="$1"
    PLACEMENT_ARGS=()
else
    MODEL_ID="Qwen/Qwen2.5-1.5B-Instruct"
    PLACEMENT_ARGS=(--device cpu --device-map single --dtype bfloat16)
fi

# Per-model results subfolder via scoped_dir() (security_eval/paths.py).
# Prevents runs for different models from overwriting each other's CSVs/plots.
# Override with RUN_TAG=<name> for a shorter folder name.
DEFAULT_TAG=$(printf '%s' "$MODEL_ID" | sed 's#[^A-Za-z0-9._-]#-#g')
export SECURITY_RUN_TAG="${RUN_TAG:-$DEFAULT_TAG}"
echo "Run tag: $SECURITY_RUN_TAG (results/plots go into a subfolder with this name)"

# Log to file instead of /dev/null so slow/failed model loads are diagnosable.
# Falls back to repo root if /kaggle/working doesn't exist.
LOG_DIR="${INFERENCE_SERVER_LOG_DIR:-/kaggle/working}"
mkdir -p "$LOG_DIR" 2>/dev/null || LOG_DIR="."

BASE_URL="http://${INFERENCE_SERVER_HOST:-127.0.0.1}:${INFERENCE_SERVER_PORT:-8000}"
READY_TIMEOUT="${INFERENCE_SERVER_READY_TIMEOUT:-600}"

# `kill -0` treats zombies as alive, so check process state instead.
server_alive() {
    local pid="$1"
    local state
    state=$(ps -o state= -p "$pid" 2>/dev/null | tr -d ' ')
    [ -n "$state" ] && [ "${state:0:1}" != "Z" ]
}

# Start server, wait for readiness, run experiment script, stop server.
# Shared by both pipelines — only the server flags and script differ.
run_phase() {
    local phase_name="$1"
    local log_file="$2"
    local python_script="$3"
    shift 3
    local extra_server_args=("$@")

    echo ""
    echo "=== $phase_name Pipeline started ==="
    echo "Inference server logs -> $log_file"
    echo "  (watch the load live from another cell with:  tail -f $log_file )"

    python -m inference_server \
        --model-id "$MODEL_ID" \
        "${PLACEMENT_ARGS[@]}" \
        "${extra_server_args[@]}" \
        >"$log_file" 2>&1 &
    local pid_server=$!

    echo "Waiting for the inference server to become ready at $BASE_URL ..."
    local ready=0 load_failed=0
    local deadline=$(( $(date +%s) + READY_TIMEOUT ))
    while [ "$(date +%s)" -lt "$deadline" ]; do
        # Bail out early on a crashed or failed load instead of waiting out the timeout.
        if grep -q "Model failed to load" "$log_file" 2>/dev/null || ! server_alive "$pid_server"; then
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
        echo "--- last 80 lines of $log_file ---"
        tail -n 80 "$log_file"
        kill "$pid_server" 2>/dev/null
        return 1
    fi

    echo "Model ready at $BASE_URL — running $python_script"
    # PY_SCRIPT_ARGS is only set by the Agent no-tools ablation; expands to nothing otherwise.
    python "$python_script" "${PY_SCRIPT_ARGS[@]}"
    local rc=$?

    if [ "$rc" -ne 0 ]; then
        echo "$phase_name pipeline failed (exit $rc) — see the log below."
        echo "--- last 80 lines of $log_file ---"
        tail -n 80 "$log_file"
    fi

    kill "$pid_server" 2>/dev/null
    wait "$pid_server" 2>/dev/null
    echo "=== $phase_name Pipeline finished (exit $rc) ==="
    return "$rc"
}

overall_rc=0

# ITERATIVE PIPELINE
# Starts the server WITHOUT --tools (external repair loop)
if [ "$RUN_ITERATIVE" = "true" ]; then
    run_phase "Iterative" "$LOG_DIR/inference_server_iterative.log" \
        security_eval/iterative/run_all_experiments.py
    [ $? -ne 0 ] && overall_rc=1
fi

# AGENT PIPELINE
# Starts the server WITH --tools (tool-calling agent)
# Reads the iterative results for the comparison plot, but can
# also be started without a prior iterative run.
if [ "$RUN_AGENT" = "true" ]; then
     # --max-tool-iterations=3 matches CONFIG["max_repair_attempts"] in config.py,
    # making the agent's tool budget a deliberate comparison against the iterative
    # loop's repair attempts (not the server default of 5).
    #
    # --tool-call-pattern: Qwen2.5-Coder emits both <tools> and Hermes-style
    # <tool_call> within the same run, so a single-tag pattern misses calls.
    # This regex accepts either as delimiter around one capture group
    # (group(1) is what _parse_tool_calls reads — must be a single group).
    # Override with TOOL_CALL_PATTERN= for a model that uses a different format.
    TOOL_CALL_PATTERN="${TOOL_CALL_PATTERN:-(?:<tool_call>|<tools>)\s*(.*?)\s*(?:</tool_call>|</tools>)}"

     # AGENT_TOOLS="" triggers a no-tools ablation: server starts without --tools
    # and --no-tools is passed to run_agent_experiment.py, which writes *_no_tools.csv
    # instead of overwriting normal results. Default = both tools (normal run).
    #
    # Distinguish "never set" vs "set to empty" — they look identical from Python
    # but behave differently here; this catches cases where the var never arrived.
    if [ -z "${AGENT_TOOLS+set}" ]; then
        echo "AGENT_TOOLS: not set in this shell -> defaulting to both tools (with-tools run)."
    elif [ -z "$AGENT_TOOLS" ]; then
        echo "AGENT_TOOLS: set to an empty string -> no-tools ablation run."
    else
        echo "AGENT_TOOLS: '$AGENT_TOOLS' -> with-tools run."
    fi

    AGENT_TOOLS="${AGENT_TOOLS-check_security verify_security_fix}"
    if [ -n "$AGENT_TOOLS" ]; then
        SERVER_TOOL_ARGS=(--tools $AGENT_TOOLS)
        PY_SCRIPT_ARGS=()
        echo "Agent Pipeline mode: WITH tools ($AGENT_TOOLS)"
    else
        SERVER_TOOL_ARGS=()
        PY_SCRIPT_ARGS=(--no-tools)
        echo "Agent Pipeline mode: NO-TOOLS ablation (--no-tools passed to run_agent_experiment.py)"
    fi

    run_phase "Agent" "$LOG_DIR/inference_server_agent.log" \
        security_eval/agent/run_agent_experiment.py \
        "${SERVER_TOOL_ARGS[@]}" \
        --max-tool-iterations 3 \
        --tool-call-pattern "$TOOL_CALL_PATTERN"
    [ $? -ne 0 ] && overall_rc=1
fi

echo ""
echo "=== Security evaluation finished ==="
exit "$overall_rc"
