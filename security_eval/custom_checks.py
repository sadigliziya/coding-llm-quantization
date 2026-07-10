"""Pattern-based security checks with no external tool dependency."""
from __future__ import annotations

import ast
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

# Patterns are regexes (matched with re.search), not plain substrings. Plain
# substring matching would flag CORRECT fixes as vulnerabilities: "eval("
# would match ast.literal_eval(, "gets(" would match widgets(, "system("
# would match os.system( (and double-count against CUSTOM_OS_SYSTEM). The
# (?<![\w.]) lookbehind requires the call NOT to be preceded by a word
# character or dot, i.e. a bare call like eval(x) - not a method/qualified
# name like ast.literal_eval(x) or model.eval().
#
# The hardcoded-secret patterns require the assigned value to actually be a
# string literal (\s*=\s*["']) - a plain "password =" substring match would
# fire on ANY assignment to that name, including the correct fix
# `password = os.environ["DB_PASSWORD"]`.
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

# Backward-compatible combined list (kept for anything that still expects it).
CUSTOM_CHECKS = PYTHON_CUSTOM_CHECKS + CPP_CUSTOM_CHECKS


def run_custom_security_checks(code: str, lang: str = "python") -> list:
    """Python-only patterns never run against C/C++ code and vice versa - a
    C++ snippet with a variable named `secret` should not trigger
    CUSTOM_HARDCODED_SEC, and Python code with a function named `gets`
    should not trigger CUSTOM_C_GETS."""
    checks = CPP_CUSTOM_CHECKS if lang in ("c", "c++", "cpp") else PYTHON_CUSTOM_CHECKS
    findings = []
    for check_id, severity, pattern, message in checks:
        if re.search(pattern, code):
            findings.append({
                "check_id": check_id,
                "severity": severity,
                "message":  message,
            })
    return findings


def check_cpp_syntax_validity(code: str) -> list:
    """Like the Python ast.parse() check below, but for C/C++ - tries
    `g++ -fsyntax-only` (falls back to clang++), which type-checks without
    producing an object file. Graceful fallback like Bandit/Semgrep: returns
    [] when neither compiler is available, so the pipeline behaves the same
    with or without one installed. Without this, C++ code could only ever be
    judged by the narrow substring patterns above - genuinely broken code
    that avoids those specific patterns would be silently counted as "passed"."""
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
    """Code that doesn't even parse can make Bandit/Semgrep silently return
    zero findings (e.g. a SyntaxError from output truncated at
    max_new_tokens), which would otherwise look identical to "no issues
    found". Returns a single HIGH finding when the code fails to
    parse/compile, so broken code can never score as "passed" just because
    static analysis couldn't run on it."""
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
