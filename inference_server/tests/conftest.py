"""Pytest fixtures that boot a real inference server as a subprocess.

The suite is deliberately black-box: it launches the server exactly the way a
user would (`python -m inference_server ...`), waits for the model to finish
loading by polling ``/health``, and then talks to it over HTTP. Nothing is
imported from the ``inference_server`` package, so the tests exercise the same
process boundary and request/response contract the real evaluators depend on.

The model is a small one (HuggingFaceTB/SmolLM2-135M-Instruct) loaded on CPU in
float32, which is the only sane combination without a GPU: float16 generation on
CPU is unsupported by torch.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pytest
import requests

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
DEVICE = "cpu"
DTYPE = "float32"  # float16 is not supported for generation on CPU.

# Repo root (parent of the inference_server package) — the cwd from which
# `python -m inference_server` can import the package. This file lives at
# inference_server/tests/conftest.py, so climb two levels.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# The first run downloads the model from the Hugging Face hub, which can take a
# while on a cold cache; loading it into memory afterwards is comparatively fast.
# Overridable so CI with a warm cache can shorten it.
STARTUP_TIMEOUT_S = float(os.environ.get("INFERENCE_SERVER_STARTUP_TIMEOUT", "600"))
# Generation on a 135M model on CPU with a small token budget is a few seconds.
REQUEST_TIMEOUT_S = float(os.environ.get("INFERENCE_SERVER_REQUEST_TIMEOUT", "120"))


def _free_port() -> int:
    """Grab an OS-assigned free port, then release it for the server to bind.

    There's an unavoidable tiny race between closing the socket and the server
    binding, but on a test host nothing else is competing for it.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _health(base_url: str) -> requests.Response | None:
    """Return the /health response, or None if the server isn't accepting yet."""
    try:
        return requests.get(f"{base_url}/health", timeout=5)
    except requests.RequestException:
        return None


def _check_alive(proc: subprocess.Popen, log_path: Path) -> None:
    if proc.poll() is not None:
        raise RuntimeError(
            f"Server process exited early with code {proc.returncode}.\n"
            f"--- server log ---\n{log_path.read_text()}"
        )


def _wait_until_connectable(base_url: str, proc: subprocess.Popen, log_path: Path) -> None:
    """Return as soon as /health answers at all (model may still be loading)."""
    deadline = time.monotonic() + STARTUP_TIMEOUT_S
    while time.monotonic() < deadline:
        _check_alive(proc, log_path)
        resp = _health(base_url)
        if resp is not None and resp.status_code == 200:
            return
        time.sleep(0.05)  # poll fast so we can still catch the loading window
    raise TimeoutError(
        f"Server did not start accepting connections within {STARTUP_TIMEOUT_S:.0f}s.\n"
        f"--- server log ---\n{log_path.read_text()}"
    )


def _wait_until_ready(base_url: str, proc: subprocess.Popen, log_path: Path) -> None:
    """Poll /health until the model reports ready, or fail with server logs.

    Fails fast (and loud) if the subprocess dies during startup rather than
    silently blocking until the timeout.
    """
    deadline = time.monotonic() + STARTUP_TIMEOUT_S
    while time.monotonic() < deadline:
        _check_alive(proc, log_path)
        resp = _health(base_url)
        if resp is not None and resp.status_code == 200 and resp.json().get("status") == "ready":
            return
        time.sleep(1.0)

    raise TimeoutError(
        f"Server did not become ready within {STARTUP_TIMEOUT_S:.0f}s.\n"
        f"--- server log ---\n{log_path.read_text()}"
    )


@contextmanager
def _running_server(log_path: Path):
    """Launch a server subprocess and clean it up. Yields (base_url, proc).

    Does not wait for readiness — the caller decides how long to wait, so this
    serves both the ready-for-the-session fixture and the catch-it-while-loading
    fixture.
    """
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    cmd = [
        sys.executable,
        "-m",
        "inference_server",
        "--model-id", MODEL_ID,
        "--device", DEVICE,
        "--dtype", DTYPE,
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    # Redirect stdout/stderr to a file rather than a PIPE: a PIPE whose buffer
    # fills (transformers/torch are chatty) would deadlock the subprocess. On
    # failure we surface the log so the reason is visible.
    with open(log_path, "w") as log_file:
        proc = subprocess.Popen(
            cmd,
            cwd=PROJECT_ROOT,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        try:
            yield base_url, proc
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


@pytest.fixture(scope="session")
def server_url(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Start the inference server once for the whole test session.

    Yields the base URL. Session scope keeps the (slow) model load to a single
    occurrence; the individual tests are fast against the already-warm server.
    """
    log_path = tmp_path_factory.mktemp("server") / "server.log"
    with _running_server(log_path) as (base_url, proc):
        _wait_until_ready(base_url, proc, log_path)
        yield base_url


@pytest.fixture
def loading_server_url(tmp_path_factory: pytest.TempPathFactory) -> str:
    """A fresh server returned the moment it accepts connections.

    The model loads in a background thread, so right after startup the server is
    up but not yet ready. This fixture is for tests that want to observe that
    window (/health -> "loading", /generate -> 503). Function-scoped: each test
    gets its own pristine process rather than racing the shared one.
    """
    log_path = tmp_path_factory.mktemp("loading-server") / "server.log"
    with _running_server(log_path) as (base_url, proc):
        _wait_until_connectable(base_url, proc, log_path)
        yield base_url
