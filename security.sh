#!/bin/bash
set -e

# ============================================================
# KONFIGURATION
# Hier anpassen bevor das Skript gestartet wird.
# Im Combined-Script können diese Werte von außen überschrieben
# werden, z.B.: RUN_AGENT=false bash security.sh
# ============================================================
MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-1.5B-Instruct}"
DEVICE="${DEVICE:-cpu}"
DTYPE="${DTYPE:-float32}"
RUN_ITERATIVE="${RUN_ITERATIVE:-true}"
RUN_AGENT="${RUN_AGENT:-true}"

# ============================================================
# DEPENDENCIES
# ============================================================
pip install -r requirements.txt
pip install bandit semgrep flawfinder dlint flake8
apt-get install -y cppcheck

# ============================================================
# ITERATIVE PIPELINE
# Server OHNE --tools starten (externer Repair-Loop)
# ============================================================
if [ "$RUN_ITERATIVE" = "true" ]; then
    echo ""
    echo "=== Iterative Pipeline starten ==="

    python -m inference_server \
        --model-id "$MODEL_ID" \
        --device "$DEVICE" \
        --dtype "$DTYPE" \
        >/dev/null 2>&1 &
    PID_ITER=$!

    python security_eval/iterative/run_all_experiments.py

    kill "$PID_ITER"
    wait "$PID_ITER" 2>/dev/null
    echo "=== Iterative Pipeline abgeschlossen ==="
fi

# ============================================================
# AGENT PIPELINE
# Server MIT --tools starten (Tool-Calling Agent)
# Liest Iterative-Ergebnisse für den Vergleichs-Plot,
# kann aber auch ohne vorherigen Iterative-Lauf gestartet werden.
# ============================================================
if [ "$RUN_AGENT" = "true" ]; then
    echo ""
    echo "=== Agent Pipeline starten ==="

    python -m inference_server \
        --model-id "$MODEL_ID" \
        --device "$DEVICE" \
        --dtype "$DTYPE" \
        --tools check_security verify_security_fix \
        >/dev/null 2>&1 &
    PID_AGENT=$!

    python security_eval/agent/run_agent_experiment.py

    kill "$PID_AGENT"
    wait "$PID_AGENT" 2>/dev/null
    echo "=== Agent Pipeline abgeschlossen ==="
fi

echo ""
echo "=== Security Evaluation abgeschlossen ==="
