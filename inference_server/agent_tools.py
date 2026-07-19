"""Agent tools. Each tool is two matching parts: a Python function that does the
work, and a JSON schema describing it to the client (name, description, params).

To add one: write the function, wrap it in a Tool with its param schema, and
register it in AVAILABLE_TOOLS.

A tool may declare a `_messages` kwarg to receive the conversation so far;
ModelRunner._run_tool detects it via introspection and passes it only to tools
that ask. It's not in the JSON schema, so the model never sees it - it's an
internal channel used by check_security/verify_security_fix for regression
warnings (see security/PROPOSAL_regression_protection_for_agent.md).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

# Per-invocation wall-clock ceiling. Model code can hang (infinite loop, blocking
# input()); this stops one call from stalling generation - and, since generation
# is serialized behind a lock, the whole server.
DEFAULT_EXECUTION_TIMEOUT_S = 30

# C++ toolchain for execute_cpp. g++ preferred (usually on Colab/Kaggle images),
# clang++ as fallback. Flags fixed server-side rather than exposed to the model.
CPP_STANDARD = "c++20"
# Correctness eval, not a benchmark: -O0 compiles faster, -Wall surfaces bugs.
CPP_COMPILE_FLAGS = ["-std=" + CPP_STANDARD, "-O0", "-Wall"]


@dataclass(frozen=True)
class Tool:
    """A callable the model can invoke, plus its self-description.

    `parameters` is a JSON Schema object for the function's args. json_schema()
    renders the OpenAI-style spec HF chat templates want in their tools= arg, so
    one object serves both the model (schema) and the runner (func).
    """

    name: str
    description: str
    parameters: dict
    func: Callable[..., str]

    def json_schema(self) -> dict:
        """OpenAI-style function schema for apply_chat_template."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


# --- Tool implementations --------------------------------------------------


def execute_python(code: str) -> str:
    """Run Python code, return combined stdout/stderr.

    Runs in a seperate interpreter process so a crash / sys.exit / global
    mutation can't take the server down. A non-zero exit or timeout comes back
    in the string rather than raised, so the agent can read it and recover.

    WARNING: runs arbitrary model code with no sandbox beyond process isolation
    and a timeout. Fine for a throwaway eval host, not for a shared/networked
    machine - containerize and drop privileges first.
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
    # Distinguish "ran cleanly, printed nothing" from "no result".
    return output if output else "[no output]"


def check_python_syntax(code: str) -> str:
    """Is `code` syntactically valid Python? Doesn't run it.

    compile() in "exec" mode parses/byte-compiles but doesn't execute, so this
    is safe in-process. Catches syntax errors only - valid code that would raise
    at runtime (NameError, ...) still reports OK. Returns "OK" or a SyntaxError
    with location and a caret at the column.
    """
    try:
        compile(code, "<submitted code>", "exec")
    except (ValueError, TypeError) as exc:
        # e.g. null bytes in the source - not a SyntaxError but still invalid.
        return f"Error: could not parse code: {exc}"
    except SyntaxError as exc:
        # Some inputs (null bytes) raise SyntaxError with no location on newer
        # Pythons; treat those as parse failures too.
        if exc.lineno is None and exc.offset is None:
            return f"Error: could not parse code: {exc.msg}"
        location = f"line {exc.lineno}" if exc.lineno else "unknown location"
        if exc.offset:
            location += f", column {exc.offset}"
        message = f"SyntaxError: {exc.msg} ({location})"
        if exc.text:
            message += f"\n    {exc.text.rstrip()}"  # echo the line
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

    Two phases: compile with a fixed toolchain (CPP_COMPILE_FLAGS), then run the
    binary. Failures report distinctly - a compile error comes back as
    "Compilation failed" plus diagnostics, a runtime crash as output plus a
    non-zero exit. So the agent gets "does it build?" vs "does it behave?" from
    one tool. Flags aren't exposed to the model (a fixed default is more robust
    for small models). Compile and run each get their own timeout.

    WARNING: runs arbitrary model-generated native code, even less contained
    than execute_python. Throwaway eval host only.
    """
    compiler = _find_cpp_compiler()
    if compiler is None:
        return (
            "Error: no C++ compiler found. Install g++ (or clang++) and ensure "
            "it is on PATH."
        )

    # Temp dir holds source + binary; removed on exit so nothing leaks.
    with tempfile.TemporaryDirectory() as workDir:
        source_path = os.path.join(workDir, "main.cpp")
        binary_path = os.path.join(workDir, "program")
        with open(source_path, "w") as source_file:
            source_file.write(code)

        # Phase 1: compile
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

        # Phase 2: run the binary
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
    return output if output else "[no output]"  # cleanly ran vs no result


def _prior_call_code(messages: Optional[List[Dict]], tool_name: str, current_code: str) -> Optional[str]:
    """`code` from the most recent prior call to `tool_name` that differs from
    `current_code` - i.e. what the model last checked, if it changed anything.

    None when there's no earlier call, or every prior call used identical code.
    Walks backward, so it compares against the most recent distinct attempt.

    AGENT_DISABLE_REGRESSION_NOTES=1 forces None so an A/B run can toggle this
    feature without reinstalling deps between runs (which could resolve a
    different transformers version and confound the comparison).
    """
    if os.environ.get("AGENT_DISABLE_REGRESSION_NOTES") == "1":
        return None
    if not messages:
        return None
    for turn in reversed(messages):
        if turn.get("role") != "assistant":
            continue
        for call in turn.get("tool_calls") or []:
            fn = call.get("function", {})
            if fn.get("name") != tool_name:
                continue
            prior_code = fn.get("arguments", {}).get("code")
            if prior_code is not None and prior_code != current_code:
                return prior_code
    return None


def _regression_suffix(findings: List[dict], prior_findings: List[dict]) -> str:
    """"" or a warning if `findings` is a regression vs `prior_findings`.

    Same standard as the iterative loop's is_better(), inverted: worse = more
    findings, or an equal count with more HIGH-severity. Equal-or-better -> no
    note; this only fires on an actual step backward.
    """
    num, num_prior = len(findings), len(prior_findings)
    high = sum(1 for f in findings if f["severity"] == "HIGH")
    high_prior = sum(1 for f in prior_findings if f["severity"] == "HIGH")
    if num > num_prior or (num == num_prior and high > high_prior):
        return (
            f"\n\nRegression warning: your PREVIOUS attempt in this "
            f"conversation had {num_prior} finding(s) ({high_prior} "
            f"HIGH-severity); this attempt has {num} finding(s) ({high} "
            "HIGH-severity) - that is WORSE. Consider reverting to your "
            "previous approach instead of building on this one."
        )
    return ""


def check_security(code: str, lang: str = "python", _messages: Optional[List[Dict]] = None) -> str:
    """Scan code for common vulnerabilities without running it - the DETECT
    phase (Bandit + custom checks for Python, cppcheck + custom for C/C++; see
    verify_security_fix for the independent VERIFY phase). `lang` is "python"
    (default) or "c++".

    Each finding gets a "Fix:" hint; hard categories (eval, pickle, hardcoded
    secrets, weak randomness) also get a worked example and a "Critical:" note.

    `_messages`, if the server passes it, lets this warn on a regression vs the
    most recent distinct check_security call. Not in the JSON schema.
    """
    from security_eval.evaluator import detect_security
    from security_eval.remediation import collect_hard_instructions, get_remediation_hint, select_remediation_example

    lang = lang if lang in ("c", "c++", "cpp") else "python"
    # Only MEDIUM/HIGH block a pass; LOW are broad advisories (e.g. B404).
    findings = [f for f in detect_security(code, {"lang": lang})["details"]["findings"]
                if f["severity"] in ("HIGH", "MEDIUM")]

    regression = ""
    prior_code = _prior_call_code(_messages, "check_security", code)
    if prior_code is not None:
        prior_findings = [f for f in detect_security(prior_code, {"lang": lang})["details"]["findings"]
                           if f["severity"] in ("HIGH", "MEDIUM")]
        regression = _regression_suffix(findings, prior_findings)

    if not findings:
        return "No security issues found." + regression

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

    return output + regression


def verify_security_fix(code: str, lang: str = "python", _messages: Optional[List[Dict]] = None) -> str:
    """Independently verify a fix - the VERIFY phase (Semgrep + dlint for
    Python, Semgrep + flawfinder for C/C++) - deliberately not check_security's
    DETECT tools, so a fix can't pass just by dodging the pattern that flagged
    it. `lang` is "python" (default) or "c++".

    Depends on these tools being installed; if none are, returns an honest
    "unavailable" notice rather than a silent "clean". Only MEDIUM/HIGH count;
    LOW are blanket advisories, reported as a count.

    `_messages`, if passed, warns on a regression vs the most recent distinct
    verify_security_fix call. Not in the JSON schema.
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

    # Only MEDIUM/HIGH block; LOW are broad advisories, not confirmed issues.
    blocking = [f for f in findings if f["severity"] in ("HIGH", "MEDIUM")]
    advisory_count = len(findings) - len(blocking)

    regression = ""
    prior_code = _prior_call_code(_messages, "verify_security_fix", code)
    if prior_code is not None:
        prior_all = verify_security(prior_code, {"lang": lang})["details"]["findings"]
        prior_blocking = [f for f in prior_all if f["severity"] in ("HIGH", "MEDIUM")]
        regression = _regression_suffix(blocking, prior_blocking)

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
        return output + regression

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

    return output + regression


# --- Registry --------------------------------------------------------------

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
    """Resolve tool names to Tool objects, in order. Raises ValueError on an
    unknown name - fail fast at startup, not mid-generation."""
    unknown = [name for name in names if name not in AVAILABLE_TOOLS]
    if unknown:
        raise ValueError(
            f"Unknown tool(s): {', '.join(unknown)}. "
            f"Available: {', '.join(available_tool_names())}."
        )
    return [AVAILABLE_TOOLS[name] for name in names]
