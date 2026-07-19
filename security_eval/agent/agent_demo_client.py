"""
Demo client for the ReAct-style security agent.

Start the server first:

    python -m inference_server --model-id Qwen/Qwen2.5-1.5B-Instruct \
        --device cpu --dtype bfloat16 \
        --tools check_security verify_security_fix

Then run:

    python security_eval/agent/agent_demo_client.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from security_eval.agent.runner import AGENT_TOOLS_EXPECTED  # noqa: E402
from security_eval.agent.tasks import AGENT_CHECK_TASKS  # noqa: E402
from security_eval.client import call_generator, wait_until_server_ready  # noqa: E402
from security_eval.evaluator import verify_security # noqa: E402
from security_eval.extract import extract_code # noqa: E402

# Reuse the shell=True task directly so the prompt can't drift from the real benchmark.
PROMPT = AGENT_CHECK_TASKS[1]["prompt"]


def _print_turn(turn: dict) -> None:
    """Prints one conversation turn including tool calls."""
    role = turn["role"]
    if role == "assistant" and turn.get("tool_calls"):
        for call in turn["tool_calls"]:
            fn = call["function"]
            print(f"[assistant -> tool call] {fn['name']}({fn['arguments']})")
        if turn.get("content"):
            print(f"[assistant] {turn['content']}")
    elif role == "tool":
        print(f"[tool: {turn.get('name')}] {turn['content']}")
    else:
        print(f"[{role}] {turn['content'].strip()}")


def main() -> None:
    wait_until_server_ready()

    request = {
        "prompt": PROMPT,
        # Extra headroom for models that narrate before calling the tool.
        "generation_params": {"max_new_tokens": 600, "temperature": 0},
    }

    print(f"Prompt: {request['prompt']}\n")
    # Fails fast if the server wasn't started with --tools check_security verify_security_fix.
    response = call_generator(request, expected_tools=AGENT_TOOLS_EXPECTED)

    print("--- conversation ---")
    for turn in response["conversation"]:
        _print_turn(turn)

    perf = response["performance"]
    model_calls = perf.get("model_calls")
    tool_calls = perf.get("tool_calls")
    if model_calls is None:
        print(
            "\nPerformance: latency="
            f"{perf['latency_seconds']:.2f}s "
            "(server has no agent-loop metrics - was it started with --tools?)"
        )
    else:
        print(f"\nPerformance: {model_calls} model call(s), {tool_calls} tool call(s), "
              f"latency={perf['latency_seconds']:.2f}s")

    # Same evaluation function used for every agent task in the benchmark.
    final_code = extract_code(response)
    print("\n--- final extracted code ---")
    print(final_code)

    full_result = verify_security(final_code, {"lang": "python"})
    print("\n--- verify_security() evaluation (Semgrep + dlint) ---")
    print(f"passed={full_result['passed']}  findings={full_result['num_findings']}")
    print(f"  {full_result['feedback']}")


if __name__ == "__main__":
    main()
