#!/bin/bash

# just an example:
pip install -r requirements.txt

python -m inference_server \
    --model-id Qwen/Qwen2.5-1.5B-Instruct \
    --device cpu \
    --dtype bfloat16 \
    --tools execute_python \
    >/dev/null 2>&1 &

pid_server=$!

python inference_server/demo/agent_demo_client.py

kill $pid_server