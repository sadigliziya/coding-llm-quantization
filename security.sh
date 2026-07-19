#!/bin/bash

# Install dependencies. The GPTQ runtime stack must go in this exact ORDER (it is
# NOT in requirements.txt for that reason — see the note there):
#   1. server / dev deps (Kaggle already has torch/transformers/accelerate);
#   2. gptqmodel + optimum — pulls the latest gptqmodel, which matches the
#      current transformers (an older one, forced by co-resolving the numpy pin,
#      imports `no_init_weights` that newer transformers removed -> ImportError);
#   3. numpy<2.1, force-reinstalled LAST so it wins over gptqmodel's numpy>=2.1.
# This mirrors main.sh / the working Kaggle example.
pip install -r requirements.txt
pip install gptqmodel optimum
pip install "numpy<2.1" --force-reinstall

# The security-eval static analysis tools (bandit, semgrep, flawfinder, dlint,
# flake8) live in requirements.txt's "Security dependencies" section, so
# they're already covered by the pip install above. cppcheck is a system
# package, not a Python one, so it can't go in requirements.txt - it's
# installed separately here.
apt-get install -y cppcheck

# ============================================================
# CONFIGURATION
# ============================================================
RUN_ITERATIVE="${RUN_ITERATIVE:-true}"
RUN_AGENT="${RUN_AGENT:-true}"

# The model to serve is the first CLI argument, so the Kaggle notebook can hand
# in the input path, e.g.:
#   bash security.sh /kaggle/input/models/qwen-lm/qwen2.5-coder/transformers/7b-instruct-gptq-int4/1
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

# Namespaces results_eval/{iterative,agent}/{results,plots} under this tag
# (security_eval/paths.py's scoped_dir()), so running this script against
# several different models (e.g. once per Kaggle notebook) doesn't overwrite
# the previous model's CSVs/plots. Defaults to a sanitized version of
# MODEL_ID; override with RUN_TAG=<name> for a shorter/friendlier folder name.
DEFAULT_TAG=$(printf '%s' "$MODEL_ID" | sed 's#[^A-Za-z0-9._-]#-#g')
export SECURITY_RUN_TAG="${RUN_TAG:-$DEFAULT_TAG}"
echo "Run tag: $SECURITY_RUN_TAG (results/plots go into a subfolder with this name)"

# Server logs go to a file rather than /dev/null: a slow or failed model load
# used to time out silently with nothing to look at. The log lives in Kaggle's
# persistent working dir so it can be tailed live (in another cell) during the
# run and exported afterwards; off-Kaggle we fall back to the repo root.
LOG_DIR="${INFERENCE_SERVER_LOG_DIR:-/kaggle/working}"
mkdir -p "$LOG_DIR" 2>/dev/null || LOG_DIR="."

BASE_URL="http://${INFERENCE_SERVER_HOST:-127.0.0.1}:${INFERENCE_SERVER_PORT:-8000}"
READY_TIMEOUT="${INFERENCE_SERVER_READY_TIMEOUT:-600}"

# Is the server *process* still running? A crashed-but-unreaped child lingers as
# a zombie that `kill -0` still reports as alive, so gate on the process state
# and treat Z (zombie/defunct) as dead.
server_alive() {
    local pid="$1"
    local state
    state=$(ps -o state= -p "$pid" 2>/dev/null | tr -d ' ')
    [ -n "$state" ] && [ "${state:0:1}" != "Z" ]
}

# Starts the inference server with the given extra flags, waits for readiness
# (bailing out early on a crashed/failed load instead of waiting out the full
# timeout, same as main.sh), runs the given python experiment script, then
# ALWAYS stops the server afterwards - regardless of whether the experiment
# succeeded. Both the iterative and the agent pipeline need this exact same
# start -> wait -> run -> cleanup shape, just with a different server flag and
# script, so it's factored out here instead of duplicated (main.sh only needs
# it once, inline).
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
    # PY_SCRIPT_ARGS (an array), if set by the caller before invoking
    # run_phase, is passed to the experiment script itself - separate from
    # extra_server_args above, which go to the inference server. Left unset
    # by every caller except the Agent phase's --no-tools ablation, so it
    # expands to nothing (no `set -u` in this script) for everyone else.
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

# ============================================================
# ITERATIVE PIPELINE
# Starts the server WITHOUT --tools (external repair loop)
# ============================================================
if [ "$RUN_ITERATIVE" = "true" ]; then
    run_phase "Iterative" "$LOG_DIR/inference_server_iterative.log" \
        security_eval/iterative/run_all_experiments.py
    [ $? -ne 0 ] && overall_rc=1
fi

# ============================================================
# AGENT PIPELINE
# Starts the server WITH --tools (tool-calling agent)
# Reads the iterative results for the comparison plot, but can
# also be started without a prior iterative run.
# ============================================================
if [ "$RUN_AGENT" = "true" ]; then
    # --max-tool-iterations must match CONFIG["max_repair_attempts"]
    # (security_eval/config.py, currently 3) so the agent's tool-call budget
    # is a deliberate comparison choice against the iterative loop's repair
    # attempts, not whatever the server's own default happens to be (5) -
    # see run_agent_experiment.py's _warn_if_tool_budget_mismatch().
    #
    # --tool-call-pattern: the server's Hermes-style default
    # (<tool_call>...</tool_call>) does NOT match Qwen2.5-Coder's documented
    # tool-call tag (<tools>{json}</tools> - see inference_server/config.py's
    # --tool-format docs). A first fix that matched only <tools> still missed
    # calls live-verified against Qwen2.5-Coder-7B-int4 on Kaggle: it emits
    # <tools> on some turns and Hermes-style <tool_call> on others within the
    # SAME run, so a single-tag pattern still lets calls through unrecognized
    # (CUSTOM_UNPARSEABLE_CODE / CUSTOM_CPP_SYNTAX_ERROR on those turns). This
    # pattern accepts either tag as the opening/closing delimiter around one
    # capture group - group(1) is what model_runner.py's _parse_tool_calls
    # reads (see its docstring), so this must stay a SINGLE capture group, not
    # split across a `(a)|(b)` alternation. Override with TOOL_CALL_PATTERN=
    # <regex> for a non-Coder model that needs the plain Hermes default.
    TOOL_CALL_PATTERN="${TOOL_CALL_PATTERN:-(?:<tool_call>|<tools>)\s*(.*?)\s*(?:</tool_call>|</tools>)}"

    # AGENT_TOOLS lets a no-tools ablation run share this same script: set
    # AGENT_TOOLS="" (and RUN_ITERATIVE=false, so the iterative phase above is
    # skipped) to start the server WITHOUT --tools and pass --no-tools through
    # to run_agent_experiment.py, which then writes *_no_tools.csv results
    # instead of overwriting the normal with-tools run's CSVs - see that
    # script's --no-tools docs for what this isolates. Defaults to both tools,
    # i.e. today's normal Agent Pipeline behavior, unchanged.
    # Diagnostic, printed BEFORE the default substitution below: distinguishes
    # "AGENT_TOOLS was never set in this shell" from "AGENT_TOOLS was set to
    # an empty string" - these look identical from the Python/Kaggle side
    # (os.environ["AGENT_TOOLS"] = "") but behave differently here, and a
    # live run silently fell back to the with-tools default because the env
    # var never reached this bash process at all. No downstream message told
    # us that - this line makes it visible directly in the log from now on.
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
