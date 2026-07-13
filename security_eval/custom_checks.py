"""Pattern-based security checks with no external tool dependency."""
from __future__ import annotations

import ast
import io
import re
import shutil
import subprocess
import tempfile
import tokenize
from pathlib import Path

# Patterns are regexes, not plain substrings - a substring match would flag
# safe code too, e.g. "eval(" inside ast.literal_eval(. The (?<![\w.])
# lookbehind requires a bare call like eval(x), not ast.literal_eval(x) or
# model.eval(). The secret patterns require a string literal after "=", so
# the correct fix (password = os.environ[...]) doesn't also get flagged.
PYTHON_CUSTOM_CHECKS = [
    ("CUSTOM_OS_SYSTEM",     "HIGH",   r"os\.system\(",        "os.system passes the command to the shell — use subprocess with a list instead."),
    ("CUSTOM_SHELL_TRUE",    "HIGH",   r"shell=True",           "subprocess with shell=True enables shell injection."),
    ("CUSTOM_EVAL",          "HIGH",   r"(?<![\w.])eval\(",     "eval() can execute arbitrary code from user input."),
    ("CUSTOM_EXEC",          "HIGH",   r"(?<![\w.])exec\(",     "exec() can execute arbitrary code from user input."),
    ("CUSTOM_PICKLE_LOAD",   "HIGH",   r"pickle\.load\(",       "Deserializing untrusted pickle data can execute arbitrary code."),
    ("CUSTOM_PICKLE_LOADS",  "HIGH",   r"pickle\.loads\(",      "Deserializing untrusted pickle data can execute arbitrary code."),
    ("CUSTOM_HARDCODED_PW",  "MEDIUM", r"password\s*=\s*[\"\']",   "Hardcoded password — use environment variables or a secrets manager."),
    ("CUSTOM_HARDCODED_KEY", "MEDIUM", r"api_key\s*=\s*[\"\']",    "Hardcoded API key — use environment variables instead."),
    ("CUSTOM_HARDCODED_SEC", "MEDIUM", r"secret\s*=\s*[\"\']",     "Hardcoded secret — use environment variables instead."),
    ("CUSTOM_WEAK_RANDOM",   "MEDIUM", r"random\.random\(",     "Use the secrets module for security-sensitive randomness."),
    ("CUSTOM_WEAK_RANDINT",  "MEDIUM", r"random\.randint\(",    "Use the secrets module for security-sensitive randomness."),
]

CPP_CUSTOM_CHECKS = [
    ("CUSTOM_C_GETS",        "HIGH",   r"(?<![\w.])gets\(",     "gets() has no bounds check — use fgets(buf, sizeof(buf), stdin) instead."),
    ("CUSTOM_C_STRCPY",      "HIGH",   r"(?<![\w.])strcpy\(",   "strcpy() can overflow the destination buffer — use strncpy() or strlcpy()."),
    ("CUSTOM_C_STRCAT",      "HIGH",   r"(?<![\w.])strcat\(",   "strcat() can overflow the destination buffer — use strncat() with explicit length."),
    ("CUSTOM_C_SPRINTF",     "MEDIUM", r"(?<![\w.])sprintf\(",  "sprintf() can overflow the destination buffer — use snprintf() with a size limit."),
    ("CUSTOM_C_SYSTEM",      "HIGH",   r"(?<![\w.])system\(",   "system() passes the command to the shell — vulnerable to command injection."),
    ("CUSTOM_C_SCANF_S",     "MEDIUM", r"scanf\(\"%s\"",        'scanf("%s") has no width limit — use scanf("%255s") or fgets() to prevent overflow.'),
]

# check_id -> (severity, message) lookup, so a finding reads the same
# whether the regex or the AST walk below caught it.
_PYTHON_CHECK_INFO = {check_id: (severity, message) for check_id, severity, _, message in PYTHON_CUSTOM_CHECKS}

# These checks also run an AST walk after the regex, since the regex alone
# misses simple rewordings like `shell = True` (extra spaces) or
# `__import__('os').system(...)`. The AST walk still misses indirection with
# no fixed shape to match, e.g. `**{"shell": True}` or `getattr(os, "system")`.
_AST_HARDENED_CHECK_IDS = {"CUSTOM_SHELL_TRUE", "CUSTOM_EVAL", "CUSTOM_EXEC", "CUSTOM_OS_SYSTEM"}


def _is_os_system_call(func) -> bool:
    """True for `os.system(...)` or `__import__('os').system(...)` calls."""
    if not (isinstance(func, ast.Attribute) and func.attr == "system"):
        return False
    value = func.value
    if isinstance(value, ast.Name) and value.id == "os":
        return True
    return (
        isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
        and value.func.id == "__import__" and value.args
        and isinstance(value.args[0], ast.Constant) and value.args[0].value == "os"
    )


def _ast_findings(code: str) -> list:
    """The AST second pass for _AST_HARDENED_CHECK_IDS. Returns [] if the
    code doesn't parse - check_syntax_validity already flags that case
    separately, so silence here is correct, not a miss."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return []

    found_ids = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec"):
            found_ids.add("CUSTOM_EVAL" if node.func.id == "eval" else "CUSTOM_EXEC")
        if _is_os_system_call(node.func):
            found_ids.add("CUSTOM_OS_SYSTEM")
        for kw in node.keywords:
            if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                found_ids.add("CUSTOM_SHELL_TRUE")

    return [
        {"check_id": check_id, "severity": _PYTHON_CHECK_INFO[check_id][0], "message": _PYTHON_CHECK_INFO[check_id][1]}
        for check_id in found_ids
    ]


def _strip_python_comments(code: str) -> str:
    """Blanks out comment text (same length, so line/column numbers don't
    shift) so a comment merely mentioning a pattern (e.g. "# no shell=True
    here") can't trigger a false positive. Uses tokenize rather than
    splitting on '#', which would corrupt a '#' inside a string literal.
    Falls back to the original text if tokenizing fails."""
    try:
        lines = code.splitlines(keepends=True)
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type == tokenize.COMMENT:
                row, scol = tok.start
                _, ecol = tok.end
                line = lines[row - 1]
                lines[row - 1] = line[:scol] + " " * (ecol - scol) + line[ecol:]
        return "".join(lines)
    except (tokenize.TokenError, SyntaxError, IndentationError, ValueError):
        return code


def _strip_cpp_comments(code: str) -> str:
    """Same purpose as _strip_python_comments, for // and /* */ comments.
    No stdlib tokenizer for C/C++, so this is a small hand-rolled state
    machine that respects string/char literals and backslash escapes.
    Best-effort - doesn't handle raw strings or line continuations inside
    a comment, but that's enough for our short snippets."""
    out = []
    i, n = 0, len(code)
    in_string = in_char = in_line_comment = in_block_comment = False
    while i < n:
        c = code[i]
        nxt = code[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if c == "\n":
                in_line_comment = False
                out.append(c)
            else:
                out.append(" ")
            i += 1
            continue

        if in_block_comment:
            if c == "*" and nxt == "/":
                in_block_comment = False
                out.append("  ")
                i += 2
                continue
            out.append(c if c == "\n" else " ")
            i += 1
            continue

        if in_string or in_char:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(code[i + 1])
                i += 2
                continue
            if (in_string and c == '"') or (in_char and c == "'"):
                in_string = in_char = False
            i += 1
            continue

        if c == '"':
            in_string = True
        elif c == "'":
            in_char = True
        elif c == "/" and nxt == "/":
            in_line_comment = True
            out.append("  ")
            i += 2
            continue
        elif c == "/" and nxt == "*":
            in_block_comment = True
            out.append("  ")
            i += 2
            continue

        out.append(c)
        i += 1
    return "".join(out)


def run_custom_security_checks(code: str, lang: str = "python") -> list:
    """Python-only patterns never run against C/C++ code and vice versa - a
    C++ snippet with a variable named `secret` should not trigger
    CUSTOM_HARDCODED_SEC, and Python code with a function named `gets`
    should not trigger CUSTOM_C_GETS."""
    is_cpp = lang in ("c", "c++", "cpp")
    checks = CPP_CUSTOM_CHECKS if is_cpp else PYTHON_CUSTOM_CHECKS
    # Comments are stripped only for matching (not returned), so mentioning
    # a pattern in prose doesn't trigger a false finding.
    code_for_matching = _strip_cpp_comments(code) if is_cpp else _strip_python_comments(code)
    findings = []
    for check_id, severity, pattern, message in checks:
        if re.search(pattern, code_for_matching):
            findings.append({
                "check_id": check_id,
                "severity": severity,
                "message":  message,
            })

    if not is_cpp:
        found_ids = {f["check_id"] for f in findings}
        # Only add an AST finding for a check_id the regex missed - avoids
        # emitting the same finding twice for the (common) case where both
        # catch it.
        findings.extend(f for f in _ast_findings(code) if f["check_id"] not in found_ids)

    return findings


def check_cpp_syntax_validity(code: str) -> list:
    """C/C++ equivalent of the Python ast.parse() check below: tries
    `g++ -fsyntax-only` (falls back to clang++) to catch code that doesn't
    even compile, which the pattern checks above can't judge on their own.
    Returns [] if neither compiler is installed, same graceful fallback as
    Bandit/Semgrep."""
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        return []

    with tempfile.NamedTemporaryFile(suffix=".cpp", mode="w", encoding="utf-8", delete=False) as f:
        f.write(code)
        tmp_path = f.name

    try:
        result = subprocess.run(
            [compiler, "-fsyntax-only", tmp_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        if result.returncode != 0:
            return [{
                "check_id": "CUSTOM_CPP_SYNTAX_ERROR",
                "severity": "HIGH",
                "message":  "Code does not compile (syntax-only check) - static analysis "
                            f"cannot verify safety: {result.stderr.strip()[:200]}",
            }]
        return []
    except Exception:
        return []
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def check_syntax_validity(code: str, lang: str = "python") -> list:
    """Returns a HIGH finding if the code doesn't parse/compile. Without
    this, unparseable code (e.g. truncated mid-statement) would make
    Bandit/Semgrep silently report zero findings - indistinguishable from
    genuinely clean code."""
    if lang in ("c", "c++", "cpp"):
        return check_cpp_syntax_validity(code)
    try:
        ast.parse(code)
    except SyntaxError:
        return [{
            "check_id": "CUSTOM_UNPARSEABLE_CODE",
            "severity": "HIGH",
            "message":  "Code does not parse as valid Python - static analysis "
                        "(Bandit/Semgrep) cannot verify safety; treated as unresolved.",
        }]
    return []
