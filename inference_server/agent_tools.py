"""This file includes all the functionality for the agent tools.
Every tool on an MCP server has two parts that must match:

- A **Python function** that does the actual work.
- A **JSON schema** that describes the tool to the client — name, description, and parameter types.

To add a tool: write its function, wrap it in a :class:`Tool` with a JSON-schema
description of its parameters, and register it in ``AVAILABLE_TOOLS``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Callable, Dict, List

# Wall-clock ceiling for a single tool invocation. Model-generated code can hang
# (infinite loop, blocking input()); the timeout keeps one tool call from
# stalling the whole generation — and, because generation is serialized behind a
# lock, the whole server.
DEFAULT_EXECUTION_TIMEOUT_S = 30

# C++ toolchain used by :func:`execute_cpp`. g++ is the default (usually
# preinstalled on Colab/Kaggle images); we fall back to clang++ if it is the
# only one present. The standard/flags are fixed server-side rather than exposed
# to the model — see ``execute_cpp`` for why.
CPP_STANDARD = "c++20"
# Correctness eval, not a benchmark: -O0 compiles faster (matters inside the
# lock-serialized agent loop) and -Wall turns likely bugs into readable compiler
# output the agent can act on next turn.
CPP_COMPILE_FLAGS = ["-std=" + CPP_STANDARD, "-O0", "-Wall"]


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


def _find_cpp_compiler() -> str | None:
    """Return the path to a C++ compiler (g++ preferred, clang++ fallback)."""
    for candidate in ("g++", "clang++"):
        path = shutil.which(candidate)
        if path:
            return path
    return None


def execute_cpp(code: str) -> str:
    """Compile a C++ program and run it, returning its combined output.

    Unlike Python, C++ is a two-phase operation: the source is first compiled
    with a fixed toolchain (see :data:`CPP_COMPILE_FLAGS`) and only the produced
    binary is run. The two phases have distinct, common failure modes, so they
    are reported distinctly — a compile error comes back labelled
    ``Compilation failed`` with the compiler diagnostics, while a runtime crash
    comes back as program output plus a non-zero exit code. That gives the agent
    the "does it even build?" vs "does it behave?" signal without needing a
    separate tool to ask each question.

    The compiler flags are intentionally *not* exposed to the model: a fixed,
    sensible default is far more robust for small models than an extra parameter
    they have to fill correctly. Both the compile and the run get their own
    :data:`DEFAULT_EXECUTION_TIMEOUT_S` ceiling.

    NOTE: this compiles and runs arbitrary, model-generated *native* code with
    no sandbox beyond process isolation and a timeout — even less contained than
    :func:`execute_python`, since there is no interpreter between the model and
    the CPU. Acceptable only for a throwaway evaluation host; harden before
    exposing on a shared or networked machine.
    """
    compiler = _find_cpp_compiler()
    if compiler is None:
        return (
            "Error: no C++ compiler found. Install g++ (or clang++) and ensure "
            "it is on PATH."
        )

    # A dedicated temp dir holds both the source and the binary; it (and the
    # binary) are removed on exit, so nothing leaks between calls.
    with tempfile.TemporaryDirectory() as workdir:
        source_path = os.path.join(workdir, "main.cpp")
        binary_path = os.path.join(workdir, "program")
        with open(source_path, "w") as source_file:
            source_file.write(code)

        # --- Phase 1: compile ------------------------------------------------
        try:
            compiled = subprocess.run(
                [compiler, *CPP_COMPILE_FLAGS, source_path, "-o", binary_path],
                capture_output=True,
                text=True,
                timeout=DEFAULT_EXECUTION_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            return f"Error: compilation timed out after {DEFAULT_EXECUTION_TIMEOUT_S}s."

        if compiled.returncode != 0:
            diagnostics = compiled.stderr.strip() or compiled.stdout.strip()
            return f"Compilation failed:\n{diagnostics}"

        # --- Phase 2: run the produced binary --------------------------------
        try:
            ran = subprocess.run(
                [binary_path],
                capture_output=True,
                text=True,
                timeout=DEFAULT_EXECUTION_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            return f"Error: execution timed out after {DEFAULT_EXECUTION_TIMEOUT_S}s."

    parts: List[str] = []
    if ran.stdout:
        parts.append(ran.stdout)
    if ran.stderr:
        parts.append(ran.stderr)
    if ran.returncode != 0:
        parts.append(f"[process exited with code {ran.returncode}]")

    output = "\n".join(part.rstrip("\n") for part in parts if part)
    # Distinguish "built and ran cleanly, printed nothing" from "no result".
    return output if output else "[no output]"


def check_security(code: str, lang: str = "python") -> str:
    """Check code for common security vulnerabilities without running it -
    the DETECT phase (Bandit + Custom Checks for Python, cppcheck + Custom
    Checks for C/C++; see verify_security_fix for the independent VERIFY
    phase). ``lang`` is ``"python"`` (default) or ``"c++"``.

    Each finding gets a "Fix:" hint; hard categories (eval, pickle,
    hardcoded secrets, weak randomness) also get a worked example and a
    "Critical:" instruction.
    """
    from security_eval.evaluator import detect_security
    from security_eval.remediation import collect_hard_instructions, get_remediation_hint, select_remediation_example

    lang = lang if lang in ("c", "c++", "cpp") else "python"
    # Same pass criterion as detect_security()/verify_security(): only
    # MEDIUM/HIGH block a pass. LOW findings (e.g. Bandit's B404 on any
    # subprocess usage) are broad advisories, not confirmed issues.
    findings = [f for f in detect_security(code, {"lang": lang})["details"]["findings"]
                if f["severity"] in ("HIGH", "MEDIUM")]
    if not findings:
        return "No security issues found."

    lines = []
    for f in findings:
        line = f"- [{f['severity']}] {f['check_id']}: {f['message']}"
        hint = get_remediation_hint(f["check_id"])
        if hint:
            line += f"\n  Fix: {hint}"
        lines.append(line)
    output = "Security issues found:\n" + "\n".join(lines)

    example = select_remediation_example(findings)
    if example:
        output += f"\n\nWorked example:\n{example}"

    hard_instructions = collect_hard_instructions(findings)
    if hard_instructions:
        output += "\n\nCritical:\n" + "\n".join(f"  - {h}" for h in hard_instructions)

    return output


def verify_security_fix(code: str, lang: str = "python") -> str:
    """Independently verify a fix - the VERIFY phase (Semgrep + dlint for
    Python, Semgrep + flawfinder for C/C++) - deliberately not
    check_security's DETECT-phase tools, so a fix can't pass just by
    evading the pattern that flagged it. ``lang`` is ``"python"`` (default)
    or ``"c++"``.

    Genuinely depends on these tools being installed; if none are
    available, returns an honest "unavailable" notice instead of a silent
    "clean". Only MEDIUM/HIGH findings count as issues - LOW findings are
    blanket advisories, reported as a count only.
    """
    import importlib.util
    import shutil

    from security_eval.evaluator import verify_security
    from security_eval.remediation import collect_hard_instructions, get_remediation_hint, select_remediation_example

    lang = lang if lang in ("c", "c++", "cpp") else "python"
    is_python = lang == "python"
    semgrep_ok = shutil.which("semgrep") is not None
    dlint_ok = is_python and (
        importlib.util.find_spec("flake8") is not None and importlib.util.find_spec("dlint") is not None
    )
    flawfinder_ok = (not is_python) and importlib.util.find_spec("flawfinder") is not None

    if not semgrep_ok and not dlint_ok and not flawfinder_ok:
        applicable_tools = "Semgrep/dlint" if is_python else "Semgrep/flawfinder"
        return (
            f"Independent verification unavailable: none of {applicable_tools} "
            "is installed on this server. This is not a security verdict - "
            "it means nothing was actually checked. Ask whoever runs the "
            f"server to install {applicable_tools}, or rely on "
            "check_security's Custom Checks instead."
        )

    findings = verify_security(code, {"lang": lang})["details"]["findings"]

    # Same pass criterion as detect_security()/verify_security(): only
    # MEDIUM/HIGH block a pass. LOW findings (e.g. Bandit-style blanket
    # advisories) are broad, not confirmed issues.
    blocking = [f for f in findings if f["severity"] in ("HIGH", "MEDIUM")]
    advisory_count = len(findings) - len(blocking)

    tool_name = "dlint" if is_python else "flawfinder"
    tools_used = " + ".join(
        name for name, ok in (("Semgrep", semgrep_ok), (tool_name, dlint_ok or flawfinder_ok)) if ok
    )
    if not blocking:
        output = f"Independent verification ({tools_used}): no blocking issues found."
        if advisory_count:
            output += (
                f" ({advisory_count} LOW-severity advisory finding(s) also reported - "
                "broad usage warnings, not confirmed vulnerabilities; they do not "
                "need to be fixed.)"
            )
        return output

    lines = []
    for f in blocking:
        line = f"- [{f['severity']}] {f['check_id']}: {f['message']}"
        hint = get_remediation_hint(f["check_id"])
        if hint:
            line += f"\n  Fix: {hint}"
        lines.append(line)
    output = f"Independent verification ({tools_used}) found issues:\n" + "\n".join(lines)

    example = select_remediation_example(blocking)
    if example:
        output += f"\n\nWorked example:\n{example}"

    hard_instructions = collect_hard_instructions(blocking)
    if hard_instructions:
        output += "\n\nCritical:\n" + "\n".join(f"  - {h}" for h in hard_instructions)

    return output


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
    "execute_cpp": Tool(
        name="execute_cpp",
        description=(
            "Compile and run a complete C++ program, returning whatever it "
            "writes to stdout/stderr. Provide a full program including any "
            "#includes and a main() function. If it does not compile, you get "
            "the compiler errors back instead of program output. The program "
            "runs in a fresh process with no persisted state between calls, so "
            "print anything you need to see."
        ),
        parameters={
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "The complete C++ source to compile and run.",
                },
            },
            "required": ["code"],
        },
        func=execute_cpp,
    ),
    "check_security": Tool(
        name="check_security",
        description=(
            "Check a snippet of Python or C++ code for common security "
            "vulnerabilities WITHOUT running it. Returns either"
            "'No security issues found.' or a list of findings with severity "
            "and a short explanation. Use this to review your own code before "
            "giving a final answer, and fix anything it flags."
        ),
        parameters={
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "The source code to check for security issues.",
                },
                "lang": {
                    "type": "string",
                    "enum": ["python", "c++"],
                    "description": "The language of the code. Defaults to python if omitted.",
                },
            },
            "required": ["code"],
        },
        func=check_security,
    ),
    "verify_security_fix": Tool(
        name="verify_security_fix",
        description=(
            "Independently verify a security fix using Semgrep plus dlint "
            "(Python) or flawfinder (C/C++) - deliberately different tools "
            "than check_security's Bandit/cppcheck, so a fix cannot pass "
            "just by evading check_security's own pattern match. Use this "
            "AFTER fixing issues check_security reported, on your corrected "
            "code (not instead of check_security, and not on unchanged "
            "code). Returns 'no issues found', a list of findings, or an "
            "honest notice if none of these verification tools is installed "
            "on this server."
        ),
        parameters={
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "The corrected source code to independently verify.",
                },
                "lang": {
                    "type": "string",
                    "enum": ["python", "c++"],
                    "description": "The language of the code. Defaults to python if omitted.",
                },
            },
            "required": ["code"],
        },
        func=verify_security_fix,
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
