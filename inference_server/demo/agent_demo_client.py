"""Agentic demo client for the inference server.

Sends a prompt that requires *running code* to answer, then prints the full
agent trace: the model's tool call, the tool's output, and the final reply.

This only does something interesting when the server was started with
``--tools execute_python`` and a tool-calling-capable model (see this folder's
README.md — Qwen2.5-1.5B-Instruct works on CPU). Against a model that doesn't
emit tool calls the conversation is just a single assistant turn.

    python inference_server/demo/agent_demo_client.py
"""

from __future__ import annotations

import time

import requests

BASE_URL = "http://127.0.0.1:8000"


def wait_until_ready(timeout_s: float = 600.0) -> None:
    """Poll /health until the model reports 'ready'."""
    print("Waiting for the model to load", end="", flush=True)
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            health = requests.get(f"{BASE_URL}/health", timeout=5).json()
        except requests.RequestException:
            health = {"status": "starting"}
        if health.get("status") == "ready":
            print(f"\nModel ready: {health.get('model_id')}\n")
            return
        print(".", end="", flush=True)
        time.sleep(2)
    raise TimeoutError("Model did not become ready in time")


def _print_turn(turn: dict) -> None:
    """Pretty-print one conversation turn, including tool calls / tool output."""
    role = turn["role"]
    if role == "assistant" and turn.get("tool_calls"):
        for call in turn["tool_calls"]:
            fn = call["function"]
            print(f"[assistant → tool call] {fn['name']}({fn['arguments']})")
        if turn.get("content"):
            print(f"[assistant] {turn['content']}")
    elif role == "tool":
        print(f"[tool: {turn.get('name')}] {turn['content']}")
    else:
        print(f"[{role}] {turn['content'].strip()}")


def main() -> None:
    wait_until_ready()

    request = {
        # A question the model answers by writing and running a real program.
        "prompt": "Use the execute_python tool to count how many prime numbers "
                  "are below 100 by printing the count, then tell me the result.",
        "generation_params": {"max_new_tokens": 256, "temperature": 0},
    }

    print(f"Prompt: {request['prompt']}\n")
    response = requests.post(f"{BASE_URL}/generate", json=request, timeout=300)
    response.raise_for_status()
    result = response.json()

    print("--- conversation ---")
    for turn in result["conversation"]:
        _print_turn(turn)

    perf = result["performance"]
    print(
        "\nPerformance: "
        f"{perf['model_calls']} model call(s), "
        f"{perf['tool_calls']} tool call(s), "
        f"{perf['output_tokens']} tokens in "
        f"{perf['total_generation_time_s']:.2f}s "
        f"({perf['tokens_per_second']:.1f} tok/s)"
    )


if __name__ == "__main__":
    main()
