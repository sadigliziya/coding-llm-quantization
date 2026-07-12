"""This file includes all the functionality for the agent tools.
Every tool on an MCP server has two parts that must match:

- A **Python function** that does the actual work.
- A **JSON schema** that describes the tool to the client — name, description, and parameter types.

To add a tool: write its function, wrap it in a :class:`Tool` with a JSON-schema
description of its parameters, and register it in ``AVAILABLE_TOOLS``.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from typing import Callable, Dict, List

# Wall-clock ceiling for a single tool invocation. Model-generated code can hang
# (infinite loop, blocking input()); the timeout keeps one tool call from
# stalling the whole generation — and, because generation is serialized behind a
# lock, the whole server.
DEFAULT_EXECUTION_TIMEOUT_S = 30


@dataclass(frozen=True)
class Tool:
    """A tool the model can call: the callable plus its self-description.

    ``parameters`` is a JSON Schema object (``{"type": "object", ...}``)
    describing the function's arguments. :meth:`json_schema` renders the full
    OpenAI-style function spec that Hugging Face chat templates expect in their
    ``tools=`` argument, so the same object serves both the model (schema) and
    the runner (``func``).
    """

    name: str
    description: str
    parameters: dict
    func: Callable[..., str]

    def json_schema(self) -> dict:
        """OpenAI-style function schema, as consumed by ``apply_chat_template``."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------


def execute_python(code: str) -> str:
    """Run a snippet of Python and return its combined stdout/stderr.

    The snippet runs in a *separate* interpreter process (not in the server
    process) so a crash, ``sys.exit``, or global-state mutation can't take the
    server down. Output is captured and returned as text; a non-zero exit or a
    timeout is reported in the returned string rather than raised, so the agent
    loop can read the error and try to recover on its next turn.

    NOTE: this executes arbitrary, model-generated code with no sandbox beyond
    process isolation and a timeout. That is acceptable for the intended use —
    an evaluation harness for coding agents on a throwaway host — but is not
    safe to expose on a shared or networked machine. Harden (containerize,
    drop privileges, restrict FS/network) before doing so.
    """
    try:
        completed = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=DEFAULT_EXECUTION_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return f"Error: execution timed out after {DEFAULT_EXECUTION_TIMEOUT_S}s."

    parts: List[str] = []
    if completed.stdout:
        parts.append(completed.stdout)
    if completed.stderr:
        parts.append(completed.stderr)
    if completed.returncode != 0:
        parts.append(f"[process exited with code {completed.returncode}]")

    output = "\n".join(part.rstrip("\n") for part in parts if part)
    # An empty string reads as "no result"; make "ran cleanly, printed nothing"
    # distinguishable from that.
    return output if output else "[no output]"


def check_python_syntax(code: str) -> str:
    """Check whether ``code`` is syntactically valid Python, without running it.

    Uses the builtin ``compile`` in "exec" mode, which parses and byte-compiles
    the source but does *not* execute it — so, unlike :func:`execute_python`,
    this is safe to run in-process and has no side effects. It only catches
    *syntax* errors; code that is syntactically valid but would fail at runtime
    (``NameError``, ``ZeroDivisionError``, ...) reports as OK.

    Returns a one-line "OK" on success, or a ``SyntaxError`` description with the
    location and a caret pointing at the offending column.
    """
    try:
        compile(code, "<submitted code>", "exec")
    except (ValueError, TypeError) as exc:
        # e.g. source containing null bytes — not a SyntaxError but not valid.
        return f"Error: could not parse code: {exc}"
    except SyntaxError as exc:
        # Some unparseable inputs (e.g. null bytes) surface as a SyntaxError with
        # no location on newer Pythons; treat those as parse failures too.
        if exc.lineno is None and exc.offset is None:
            return f"Error: could not parse code: {exc.msg}"
        location = f"line {exc.lineno}" if exc.lineno else "unknown location"
        if exc.offset:
            location += f", column {exc.offset}"
        message = f"SyntaxError: {exc.msg} ({location})"
        if exc.text:
            # Echo the offending line with a caret under the reported column.
            message += f"\n    {exc.text.rstrip()}"
            if exc.offset and exc.offset >= 1:
                message += "\n    " + " " * (exc.offset - 1) + "^"
        return message
    return "Syntax OK: no errors found."


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

AVAILABLE_TOOLS: Dict[str, Tool] = {
    "execute_python": Tool(
        name="execute_python",
        description=(
            "Execute a snippet of Python 3 code and return whatever it writes to "
            "stdout/stderr. Use this to run code, check results, or test a "
            "solution. The snippet runs in a fresh process with no persisted "
            "state between calls, so print anything you need to see."
        ),
        parameters={
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "The Python source to execute.",
                },
            },
            "required": ["code"],
        },
        func=execute_python,
    ),
    "check_python_syntax": Tool(
        name="check_python_syntax",
        description=(
            "Check whether a snippet of Python 3 code is syntactically valid "
            "WITHOUT running it. Returns 'Syntax OK' or the SyntaxError with its "
            "location. Use this to validate code before running it. It does not "
            "execute the code, so runtime errors (NameError, ZeroDivisionError, "
            "...) are not detected."
        ),
        parameters={
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "The Python source to syntax-check.",
                },
            },
            "required": ["code"],
        },
        func=check_python_syntax,
    ),
}


def available_tool_names() -> List[str]:
    """Names of every registered tool (used to constrain the CLI ``--tools``)."""
    return list(AVAILABLE_TOOLS)


def get_tools(names: List[str]) -> List[Tool]:
    """Resolve tool names to :class:`Tool` objects, preserving order.

    Raises ``ValueError`` naming the unknown tool(s) — a fail-fast at startup is
    far better than discovering a typo mid-generation.
    """
    unknown = [name for name in names if name not in AVAILABLE_TOOLS]
    if unknown:
        raise ValueError(
            f"Unknown tool(s): {', '.join(unknown)}. "
            f"Available: {', '.join(available_tool_names())}."
        )
    return [AVAILABLE_TOOLS[name] for name in names]
