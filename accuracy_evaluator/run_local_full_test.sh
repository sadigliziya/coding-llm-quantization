#!/usr/bin/env bash
#
# run_local_full_test.sh — one-command LOCAL end-to-end test of the project.
#
# Lives inside accuracy_evaluator/ (this module owns it), but still exercises the
# whole local pipeline. Mirrors how the Colab launcher (run_script_on_colab.ipynb)
# invokes a single script that "takes care of everything". It does NOT modify any
# module — it only runs the demos each module already ships.
#
# What it does
#   Phase 1 (offline, always — no server, no model, no network after install):
#     1. install requirements
#     2. accuracy: mock demo         -> results_{oracle,buggy,empty}.jsonl
#     3. accuracy: unittest suite
#     4. accuracy: plots             -> accuracy_evaluator/plots/*.png
#     5. security: offline mock demo (reference: security_eval/iterative/run_demo.py)
#   Phase 2 (live, opt-in with RUN_LIVE=1):
#     6. start inference_server on CPU, WITHOUT --tools (single-turn)
#     7. accuracy: live demo         -> results_live.jsonl  (waits for /health)
#     8. accuracy: live plots        -> accuracy_evaluator/plots_live/*.png
#     9. stop the server
#
# Usage (paths resolve from the script's own location, so run it from anywhere):
#     bash accuracy_evaluator/run_local_full_test.sh             # from the repo root
#     bash run_local_full_test.sh                                # from inside accuracy_evaluator/
#     RUN_LIVE=1 bash accuracy_evaluator/run_local_full_test.sh  # also run the live server path
#
# Knobs (environment variables):
#     RUN_LIVE=1        also start the server and run the live accuracy demo (default 0)
#     RUN_SECURITY=0    skip the security offline demo (default 1)
#     SKIP_INSTALL=1    skip 'pip install -r requirements.txt' (default 0)
#     MODEL=...         live model id (default HuggingFaceTB/SmolLM2-135M-Instruct)
#     DTYPE=...         live dtype   (default float32 — required on CPU)
#     PYTHON=...        python executable (default python)
#
# Note: the live model is tiny/CPU-friendly, so it proves the PIPELINE runs
# end-to-end against a real server; it is not expected to score well on the
# benchmarks. Does not touch the security or inference_server source.

set -u

# This script lives inside accuracy_evaluator/. Resolve both its own directory
# (ACC) and the repo root (one level up) from $0, so cross-module paths
# (requirements.txt, inference_server, security_eval) still work regardless of
# the current working directory it is invoked from.
ACC="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$ACC/.." && pwd)"
PYTHON="${PYTHON:-python}"
MODEL="${MODEL:-HuggingFaceTB/SmolLM2-135M-Instruct}"
DTYPE="${DTYPE:-float32}"

cd "$REPO_ROOT"

PASS=0; FAIL=0; SKIP=0
SUMMARY=""
ok()   { PASS=$((PASS+1)); SUMMARY="${SUMMARY}  PASS  $1"$'\n'; echo "  [OK]   $1"; }
bad()  { FAIL=$((FAIL+1)); SUMMARY="${SUMMARY}  FAIL  $1"$'\n'; echo "  [FAIL] $1"; }
skipd(){ SKIP=$((SKIP+1)); SUMMARY="${SUMMARY}  SKIP  $1"$'\n'; echo "  [SKIP] $1"; }

section() { echo ""; echo "=============================================================="; echo "  $1"; echo "=============================================================="; }

# -------------------------------------------------------------------------
section "Phase 1 — offline (no server, no model)"

if [ "${SKIP_INSTALL:-0}" = "1" ]; then
    skipd "pip install -r requirements.txt (SKIP_INSTALL=1)"
else
    echo "-> installing requirements"
    if "$PYTHON" -m pip install -r "$REPO_ROOT/requirements.txt"; then ok "pip install"; else bad "pip install"; fi
fi

echo "-> accuracy: mock demo (oracle / buggy / empty)"
if ( cd "$ACC" && "$PYTHON" run_demo.py ); then ok "accuracy mock demo -> results_{oracle,buggy,empty}.jsonl"; else bad "accuracy mock demo"; fi

echo "-> accuracy: unittest suite"
if ( cd "$ACC" && "$PYTHON" -m unittest discover -s tests ); then ok "accuracy tests"; else bad "accuracy tests"; fi

echo "-> accuracy: plots from mock results"
if ( cd "$ACC" && "$PYTHON" plot_results.py results_oracle.jsonl results_buggy.jsonl results_empty.jsonl --outdir plots ); then
    ok "accuracy plots -> accuracy_evaluator/plots/*.png"
else
    bad "accuracy plots"
fi

if [ "${RUN_SECURITY:-1}" = "1" ]; then
    echo "-> security: offline mock demo (reference pipeline, no server)"
    if ( cd "$REPO_ROOT" && "$PYTHON" security_eval/iterative/run_demo.py ); then ok "security mock demo"; else bad "security mock demo"; fi
else
    skipd "security offline mock demo (RUN_SECURITY=0)"
fi

# -------------------------------------------------------------------------
section "Phase 2 — live inference server (opt-in)"

if [ "${RUN_LIVE:-0}" = "1" ]; then
    echo "-> starting inference_server (model=$MODEL, dtype=$DTYPE, device=cpu, NO --tools)"
    echo "   logs: $REPO_ROOT/server.log"
    "$PYTHON" -m inference_server --model-id "$MODEL" --device cpu --dtype "$DTYPE" \
        > "$REPO_ROOT/server.log" 2>&1 &
    SERVER_PID=$!
    trap 'kill "$SERVER_PID" 2>/dev/null' EXIT
    echo "   server PID=$SERVER_PID (run_demo_live.py polls /health and waits for readiness)"

    echo "-> accuracy: live demo against the running server"
    if ( cd "$ACC" && "$PYTHON" run_demo_live.py ); then ok "accuracy live demo -> results_live.jsonl"; else bad "accuracy live demo"; fi

    echo "-> accuracy: plots from live results"
    if ( cd "$ACC" && "$PYTHON" plot_results.py results_live.jsonl --outdir plots_live ); then
        ok "accuracy live plots -> accuracy_evaluator/plots_live/*.png"
    else
        bad "accuracy live plots"
    fi

    echo "-> stopping inference_server (PID=$SERVER_PID)"
    kill "$SERVER_PID" 2>/dev/null
    trap - EXIT
else
    skipd "live server + accuracy live demo (set RUN_LIVE=1 to enable)"
fi

# -------------------------------------------------------------------------
section "Summary"
printf "%s" "$SUMMARY"
echo "--------------------------------------------------------------"
echo "  PASS=$PASS  FAIL=$FAIL  SKIP=$SKIP"
echo "=============================================================="

[ "$FAIL" -eq 0 ]
