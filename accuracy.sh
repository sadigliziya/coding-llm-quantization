#!/bin/bash
#
# accuracy.sh - Kaggle-ready accuracy evaluation for ONE model.
#
# The counterpart of security.sh, for the accuracy evaluator. Same shape:
# install deps -> start the inference server -> wait for /health -> run the
# experiment -> plot -> always stop the server. Run it once per model (we have
# one Kaggle notebook per model):
#
#   bash accuracy.sh /kaggle/input/models/qwen-lm/qwen2.5-coder/transformers/7b-instruct-gptq-int4/1
#
# By default the server is started WITHOUT --tools: the accuracy evaluator grades
# plain single-turn generation (the "direct" baseline). AGENTIC=1 flips that on -
# see the AGENTIC knob below - to measure whether letting the model test its own
# code first raises pass@1. The two are separate runs with distinct tags, so they
# sit side by side in the plots. Grading is identical either way; only how the
# model produces the code differs.
#
# The intended study, per model:
#   bash accuracy.sh <model>              # baseline, all six datasets
#   AGENTIC=1 bash accuracy.sh <model>    # agentic, humaneval/mbpp + both C++
#
# ---------------------------------------------------------------------------
# Knobs (environment variables)
#
#   RUN_TAG=<name>      label for this run. Names the results/plots subfolder
#                       AND is used verbatim as the config_id in every result
#                       row, so it becomes the plot legend when the four models
#                       are compared. Defaults to a readable slug derived from
#                       the model path (see default_tag below).
#   ACCURACY_OUT_DIR=   where results/plots go (default: /kaggle/working/accuracy,
#                       falling back to ./accuracy_results off-Kaggle). On Kaggle
#                       only /kaggle/working survives the session, so results must
#                       NOT be written into the cloned repo.
#   AGENTIC=1           agentic run instead of the direct baseline: start the
#                       server with --tools execute_python execute_cpp and tell
#                       the model (via a system prompt) to test its code before
#                       answering. Appends '-agentic' to the run tag so it does
#                       not overwrite or collide with the baseline. Default
#                       datasets become "humaneval mbpp humaneval_cpp mbpp_cpp"
#                       (the _plus variants are dropped: agentic is ~3-5x slower
#                       per problem, so the heavy EvalPlus sets are impractical).
#                       Tunable: MAX_TOOL_ITERATIONS (default 3), TOOL_CALL_PATTERN
#                       (default matches Qwen2.5-Coder, as in security.sh).
#   ACCURACY_DATASET_SOURCE=strict|auto|offline
#                       default 'strict': fail loudly if the real datasets cannot
#                       be pulled from the hub, instead of silently falling back
#                       to the 3-4 row bundled samples and reporting a pass@1
#                       measured over ~14 problems as if it were the real thing.
#                       A Kaggle notebook with internet DISABLED will fail here -
#                       that is the point. Enable internet for the notebook.
#   DATASETS="humaneval humaneval_plus"
#                       which benchmarks to run. Default is ALL SIX (~1521
#                       problems: 963 Python + 558 C++), which is a long run -
#                       see the note below. Valid names:
#                         Python: humaneval mbpp humaneval_plus mbpp_plus
#                         C++   : humaneval_cpp mbpp_cpp   (MultiPL-E; needs g++)
#   LIMIT=2             first N problems per dataset. Smoke test only - the run
#                       is then NOT a reportable score.
#   MAX_TOKENS=512      generation budget per sample; the main runtime lever.
#   TIMEOUT=10          per-sample sandbox budget, seconds. Raise it if MBPP+
#                       reports timeouts: its EvalPlus harnesses are large, and a
#                       false timeout on a slow box is a grading artifact of the
#                       hardware rather than a property of the model.
#   INFERENCE_SERVER_READY_TIMEOUT=600
#   INFERENCE_SERVER_LOG_DIR / _HOST / _PORT
#
# Smoke test first (~2 min), then the real run:
#   DATASETS="humaneval mbpp humaneval_cpp" LIMIT=2 bash accuracy.sh <model>
#   bash accuracy.sh <model>
#
# On runtime: all six datasets is ~1521 sequential generations, which can exceed
# a Kaggle session against a 7B. If it does not fit, drop MAX_TOKENS or pick a
# subset. A defensible smaller study, rather than an arbitrary one:
#   DATASETS="humaneval humaneval_plus humaneval_cpp"
# i.e. the SAME 164 problems three ways - Python, Python with EvalPlus's stronger
# tests, and C++ - so quantization is the only variable across the comparison.
# ---------------------------------------------------------------------------

# Install dependencies. The GPTQ runtime stack must go in this exact ORDER (it is
# NOT in requirements.txt for that reason - see the note there):
#   1. server / dev deps (Kaggle already has torch/transformers/accelerate);
#   2. gptqmodel + optimum - pulls the latest gptqmodel, which matches the
#      current transformers (an older one, forced by co-resolving the numpy pin,
#      imports `no_init_weights` that newer transformers removed -> ImportError);
#   3. numpy<2.1, force-reinstalled LAST so it wins over gptqmodel's numpy>=2.1.
# This mirrors main.sh / security.sh / the working Kaggle example.
#
# The accuracy evaluator needs nothing beyond requirements.txt (requests for the
# HTTP client, datasets for the benchmarks, matplotlib for the plots, tqdm for
# the progress bar).
pip install -r requirements.txt
pip install gptqmodel optimum
pip install "numpy<2.1" --force-reinstall

# g++ is the one system package this needs: the C++ benchmarks (MultiPL-E) are
# graded by compiling and running, and their prompts #include <bits/stdc++.h>,
# which is GCC's. Preinstalled on Kaggle/Colab, so this is normally a no-op -
# it's here so a plain container works too. (Same reason security.sh apt-gets
# cppcheck: a compiler can't live in requirements.txt.) Only the C++ datasets
# need it; the Python-only selections run fine without.
command -v g++ >/dev/null 2>&1 || apt-get install -y g++

# The model to serve is the first CLI argument, so the Kaggle notebook can hand
# in the input path. A passed model uses the server's GPU defaults (--device
# cuda, --device-map auto, --dtype auto), which is what the Kaggle inputs (fp and
# GPTQ) need; the server auto-detects GPTQ 4/8-bit from the path. With no
# argument we fall back to a small model on CPU - the local demo, no GPU needed.
if [ -n "$1" ]; then
    MODEL_ID="$1"
    PLACEMENT_ARGS=()
else
    MODEL_ID="Qwen/Qwen2.5-1.5B-Instruct"
    PLACEMENT_ARGS=(--device cpu --device-map single --dtype bfloat16)
fi

# A short, readable label for the model. security.sh sanitizes the whole
# MODEL_ID, which is fine for a directory name but not here: this tag is also the
# config_id printed in the plot legends, and the full Kaggle path
# (/kaggle/input/models/qwen-lm/.../7b-instruct-gptq-int4/1) makes an unreadable
# one. Kaggle inputs end in a numeric version segment, so a bare basename would
# give the useless tag "1" - step up one level when that happens.
default_tag() {
    local id="${1%/}"
    local base
    base="$(basename "$id")"
    if printf '%s' "$base" | grep -qE '^[0-9]+$'; then
        base="$(basename "$(dirname "$id")")"
    fi
    printf '%s' "$base" | sed 's#[^A-Za-z0-9._-]#-#g'
}
TAG="${RUN_TAG:-$(default_tag "$MODEL_ID")}"

# ---------------------------------------------------------------------------
# AGENTIC vs. baseline (direct) configuration.
#
# Baseline: no --tools, no system prompt, all six datasets.
# Agentic:  server started with the two execution tools, run_demo_live.py sent
#           --agentic (which adds the "test your code first" system prompt), and
#           a '-agentic' tag suffix so the two runs never collide - they are
#           compared, not merged.
# ---------------------------------------------------------------------------
SERVER_TOOL_ARGS=()
AGENTIC_ARGS=()
if [ "${AGENTIC:-0}" = "1" ]; then
    TAG="${TAG}-agentic"
    # execute_python AND execute_cpp: an agentic run may span both languages, and
    # the per-problem system prompt points each at its own tool. execute_cpp
    # needs g++, already ensured above.
    #
    # --tool-call-pattern. Qwen2.5-Coder does not reliably use the Hermes tags:
    # live dumps show 7B-int4 emitting the call as an EMBEDDED ```json { ... }
    # fence, after the function and some prose, in a single turn. The server's
    # built-in ```json fallback only fires when the fence is the WHOLE turn
    # (it is anchored ^...$), so an embedded one is missed and the loop never
    # runs. This pattern adds the ```json fence as a third opening/closing
    # delimiter alongside <tool_call>/<tools>, and since the server searches it
    # with finditer (not anchored) it catches the embedded call. Backticks are
    # written \x60 so bash does not treat them as command substitution; the
    # server compiles the pattern with re.DOTALL. Still ONE capture group (the
    # payload), as model_runner._parse_tool_calls requires. Override for a model
    # that uses different syntax.
    TOOL_CALL_PATTERN="${TOOL_CALL_PATTERN:-(?:\x60\x60\x60json\s*|<tool_call>\s*|<tools>\s*)(.*?)(?:\s*\x60\x60\x60|\s*</tool_call>|\s*</tools>)}"
    SERVER_TOOL_ARGS=(
        --tools execute_python execute_cpp
        --max-tool-iterations "${MAX_TOOL_ITERATIONS:-3}"
        --tool-call-pattern "$TOOL_CALL_PATTERN"
    )
    AGENTIC_ARGS=(--agentic)
    # Agentic is ~3-5x slower per problem (multiple model calls each), so the
    # default set drops the large _plus benchmarks. Overridable with DATASETS.
    DATASETS="${DATASETS:-humaneval mbpp humaneval_cpp mbpp_cpp}"
fi

# Results must land somewhere that survives the session: on Kaggle only
# /kaggle/working does, and the cloned repo does not. Namespaced per run so the
# four models' notebooks don't overwrite each other's CSVs/plots.
OUT_ROOT="${ACCURACY_OUT_DIR:-/kaggle/working/accuracy}"
if ! mkdir -p "$OUT_ROOT" 2>/dev/null; then
    OUT_ROOT="./accuracy_results"
    mkdir -p "$OUT_ROOT"
fi
OUT_DIR="$OUT_ROOT/$TAG"
mkdir -p "$OUT_DIR"
RESULTS_JSONL="$OUT_DIR/results_live.jsonl"

# Refuse the bundled-sample fallback unless explicitly told otherwise: see the
# knobs block above.
export ACCURACY_DATASET_SOURCE="${ACCURACY_DATASET_SOURCE:-strict}"

echo "=== Accuracy evaluation ==="
echo "  model:    $MODEL_ID"
echo "  mode:     $([ "${AGENTIC:-0}" = "1" ] && echo 'AGENTIC (--tools; model tests its code first)' || echo 'baseline (direct, no tools)')"
echo "  run tag:  $TAG   (this is the config_id in the results and plots)"
echo "  output:   $OUT_DIR"
echo "  datasets: ${DATASETS:-all six (~1521 problems: 963 Python + 558 C++)}${LIMIT:+  (LIMIT=$LIMIT - SMOKE TEST, not a reportable score)}"
echo "  C++ compiler: $(command -v g++ || command -v clang++ || echo 'NONE - C++ datasets will fail fast')"
echo "  dataset source policy: $ACCURACY_DATASET_SOURCE"

# Server logs go to a file rather than /dev/null: a slow or failed model load
# used to time out silently with nothing to look at. The log lives in Kaggle's
# persistent working dir so it can be tailed live (in another cell) during the
# run and exported afterwards; off-Kaggle we fall back to the repo root.
LOG_DIR="${INFERENCE_SERVER_LOG_DIR:-/kaggle/working}"
mkdir -p "$LOG_DIR" 2>/dev/null || LOG_DIR="."
LOG_FILE="$LOG_DIR/inference_server_accuracy.log"
echo "Inference server logs -> $LOG_FILE"
echo "  (watch the load live from another cell with:  tail -f $LOG_FILE )"

BASE_URL="http://${INFERENCE_SERVER_HOST:-127.0.0.1}:${INFERENCE_SERVER_PORT:-8000}"
READY_TIMEOUT="${INFERENCE_SERVER_READY_TIMEOUT:-600}"

# SERVER_TOOL_ARGS is empty for the baseline (no --tools) and carries the two
# execution tools + agent-loop config when AGENTIC=1. See the config block above.
python -m inference_server \
    --model-id "$MODEL_ID" \
    "${PLACEMENT_ARGS[@]}" \
    "${SERVER_TOOL_ARGS[@]}" \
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

# Stop the server however we leave this script - including Ctrl-C or a Kaggle
# cell interrupt partway through an hours-long run, which a plain kill at the
# bottom would miss, leaving the GPU pinned.
cleanup() {
    kill "$pid_server" 2>/dev/null
    wait "$pid_server" 2>/dev/null
}
trap cleanup EXIT INT TERM

# Wait for the server to be ready before running the experiment. The model loads
# in a background thread inside the server, so a load failure leaves the process
# up with /health stuck on "loading" - a naive wait would then hang for the whole
# timeout. Catch the failure early instead: the loader logs "Model failed to
# load" on any load exception, and a hard crash kills the process.
echo "Waiting for the inference server to become ready at $BASE_URL ..."
ready=0
load_failed=0
deadline=$(( $(date +%s) + READY_TIMEOUT ))
while [ "$(date +%s)" -lt "$deadline" ]; do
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
    exit 1
fi

echo "Model ready at $BASE_URL - starting the accuracy evaluation."

# Optional knobs are expanded as arrays so that an unset one contributes NO
# argument at all (an empty "" would be parsed as a value and break argparse).
DATASET_ARGS=()
[ -n "${DATASETS:-}" ] && DATASET_ARGS=(--datasets $DATASETS)
LIMIT_ARGS=()
[ -n "${LIMIT:-}" ] && LIMIT_ARGS=(--limit "$LIMIT")
MAX_TOKENS_ARGS=()
[ -n "${MAX_TOKENS:-}" ] && MAX_TOKENS_ARGS=(--max-tokens "$MAX_TOKENS")
TIMEOUT_ARGS=()
[ -n "${TIMEOUT:-}" ] && TIMEOUT_ARGS=(--timeout "$TIMEOUT")

# run_demo_live.py imports the accuracy_eval package by relative name, so it runs
# from its own directory; the output path is absolute, so it still lands in
# $OUT_DIR. It polls /health itself as well - harmless, and it keeps the script
# honest if the readiness probe above ever drifts.
(
    cd accuracy_evaluator && python run_demo_live.py \
        --base-url "$BASE_URL" \
        --out "$RESULTS_JSONL" \
        --config-id "$TAG" \
        "${DATASET_ARGS[@]}" \
        "${LIMIT_ARGS[@]}" \
        "${MAX_TOKENS_ARGS[@]}" \
        "${TIMEOUT_ARGS[@]}" \
        "${AGENTIC_ARGS[@]}"
)
experiment_rc=$?

if [ "$experiment_rc" -ne 0 ]; then
    echo "ERROR: the accuracy evaluation failed (exit $experiment_rc) - see the log below."
    echo "--- last 80 lines of $LOG_FILE ---"
    tail -n 80 "$LOG_FILE"
fi

# Plot whatever was graded. Rows are streamed to the JSONL as they are produced,
# so even a run that died partway leaves a valid file worth plotting - hence this
# is gated on the file existing, not on experiment_rc.
#
# --by-language keeps Python and C++ in separate folders (plots/python/,
# plots/cpp/): they answer different questions, and a C++ bar sitting next to the
# Python ones invites reading a language gap as a quantization effect.
if [ -s "$RESULTS_JSONL" ]; then
    echo "Plotting -> $OUT_DIR/plots/<language>/"
    ( cd accuracy_evaluator && python plot_results.py "$RESULTS_JSONL" \
        --outdir "$OUT_DIR/plots" --by-language ) \
        || echo "WARNING: plotting failed (the results JSONL is still intact)."
else
    echo "WARNING: no results were written to $RESULTS_JSONL - nothing to plot."
fi

echo ""
echo "=== Accuracy evaluation finished (exit $experiment_rc) ==="
echo "  results: $RESULTS_JSONL"
echo "  plots:   $OUT_DIR/plots/{python,cpp}/"
exit "$experiment_rc"
