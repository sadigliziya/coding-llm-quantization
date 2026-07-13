"""
Demo client for the security evaluation pipeline's ReAct-style agent loop -
analogous to inference_server/demo/agent_demo_client.py, but exercises the
check_security tool instead of execute_python.

Requires a server started with both tools in AGENT_TOOLS_EXPECTED
(agent/runner.py) enabled and a tool-calling-capable model (see
inference_server/demo/README.md - Qwen2.5-1.5B-Instruct works on CPU):

    python -m inference_server --model-id Qwen/Qwen2.5-1.5B-Instruct \
        --device cpu --dtype bfloat16 \
        --tools check_security verify_security_fix

Then, in a second terminal:

    python security_eval/agent/agent_demo_client.py

Separate from security_eval/iterative/demo_client.py, which demonstrates the
OTHER agent style this project already has: an iterative generate -> check ->
repair loop (security_eval/iterative/runner.py) that already satisfies the
project's "Security-Repair Agent" requirement on its own. This script shows a
second, complementary style - the model calling a security tool on itself,
ReAct-style, within a single /generate call - not a replacement for the loop.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from security_eval.agent.runner import AGENT_TOOLS_EXPECTED  # noqa: E402
from security_eval.agent.tasks import AGENT_CHECK_TASKS  # noqa: E402
from security_eval.client import call_generator, wait_until_server_ready  # noqa: E402
from security_eval.evaluator import evaluate_security  # noqa: E402
from security_eval.extract import extract_code  # noqa: E402

# The shell=True task from run_tool_calling_experiment()'s own task set
# (AGENT_CHECK_TASKS[1]) - one shared source for the prompt wording instead
# of a second, drifting copy here.
PROMPT = AGENT_CHECK_TASKS[1]["prompt"]


def _print_turn(turn: dict) -> None:
    """Pretty-print one conversation turn, including tool calls / tool output."""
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
        # Higher than the usual 400: a model that narrates its plan before
        # acting ("Step 1... Step 2..." before ever reaching a tool call)
        # needs more budget to still get there.
        "generation_params": {"max_new_tokens": 600, "temperature": 0},
    }

    print(f"Prompt: {request['prompt']}\n")
    # Fail fast with a clear message if this server isn't the one started
    # with --tools check_security verify_security_fix, instead of silently
    # getting a single-turn reply and a confusing "no tool call happened"
    # result.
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

    # Compare what the model's own check_security tool saw with the full
    # Security-axis evaluator (Custom Checks + Bandit + Semgrep). The tool is
    # deliberately a narrower subset (see inference_server.agent_tools.
    # check_security's docstring - Python-only, no Bandit/Semgrep/C++), so the
    # full evaluator may still flag things the model's own tool call didn't
    # see - shown here on purpose, not hidden.
    final_code = extract_code(response)
    print("\n--- final extracted code ---")
    print(final_code)

    full_result = evaluate_security(final_code, {"lang": "python"})
    print("\n--- full Security-axis evaluation (Custom Checks + Bandit + Semgrep) ---")
    print(f"passed={full_result['passed']}  findings={full_result['num_findings']}")
    print(f"  {full_result['feedback']}")


if __name__ == "__main__":
    main()
