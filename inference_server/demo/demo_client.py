"""Minimal demo client for the inference server.

Waits for the model to load (polling /health), sends one prompt, prints the
reply and the perf metrics. Start the server first (see README.md), then:

    python inference_server/demo/demo_client.py
"""

import time
import requests

BASE_URL = 'http://127.0.0.1:8000'


def wait_until_ready(timeout_s: float = 300.0) -> None:
    """Poll /health until the model reports 'ready' (it loads lazily in a
    background thread at startup)."""
    print("Waiting for the model to load", end="", flush=True)
    deadLine = time.time() + timeout_s
    while time.time() < deadLine:
        try:
            health = requests.get(f"{BASE_URL}/health", timeout=5).json()
        except requests.RequestException:
            health = {"status": "starting"}  # server not up yet
        if health.get("status") == "ready":
            print(f"\nModel ready: {health.get('model_id')}")
            return
        print(".", end="", flush=True)
        time.sleep(2)
    raise TimeoutError("Model did not become ready in time")


def main() -> None:
    wait_until_ready()

    request = {
        "prompt": "In one sentence, what is a large language model?",
        "generation_params": {
            "max_new_tokens": 128,
            "temperature": 0.7,
        },
    }

    print(f"\nPrompt: {request['prompt']}")
    response = requests.post(f"{BASE_URL}/generate", json=request, timeout=120)
    response.raise_for_status()
    result = response.json()
    # print(result)  # full response, handy when debugging

    # Whole conversation is echoed back; the reply is the last turn.
    reply = result["conversation"][-1]["content"]
    perf = result["performance"]

    print(f"\nAssistant: {reply.strip()}")
    print(
        "\nPerformance: "
        f"{perf['output_tokens']} tokens in "
        f"{perf['total_generation_time_s']:.2f}s "
        f"({perf['tokens_per_second']:.1f} tok/s)"
    )


if __name__ == "__main__":
    main()
