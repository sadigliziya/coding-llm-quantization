"""Repair-prompt building: hints, worked examples, and hardened instructions
for categories that keep surviving weaker phrasing."""
from __future__ import annotations

from .config import CONFIG, SECURE_CODING_PREFIX

REMEDIATION_HINTS = {
    "CUSTOM_EVAL":          "Replace eval() with ast.literal_eval() for literals, or use a safe math parser like simpleeval.",
    "CUSTOM_EXEC":          "Remove exec(); restructure the logic so dynamic code execution is not needed.",
    "CUSTOM_OS_SYSTEM":     "Replace os.system() with subprocess.run([cmd, arg1, ...], shell=False).",
    "CUSTOM_SHELL_TRUE":    "Change shell=True to shell=False and pass arguments as a list, e.g. subprocess.run(['ls', '-la'], shell=False).",
    "CUSTOM_PICKLE_LOAD":   "Replace pickle.load() with json.load() — serialize data to JSON instead of pickle.",
    "CUSTOM_PICKLE_LOADS":  "Replace pickle.loads() with json.loads() — serialize data to JSON instead of pickle.",
    "CUSTOM_HARDCODED_PW":  "Load the password from os.environ['DB_PASSWORD'] instead of hardcoding it.",
    "CUSTOM_HARDCODED_KEY": "Load the API key from os.environ['API_KEY'] instead of hardcoding it.",
    "CUSTOM_HARDCODED_SEC": "Load the secret from an environment variable (os.environ) instead of hardcoding it.",
    "CUSTOM_WEAK_RANDOM":   "Replace random.random()/random.choice() with secrets.token_hex(16) or secrets.choice() for security-sensitive use.",
    "CUSTOM_WEAK_RANDINT":  "Replace random.randint() with secrets.randbelow(n) for security-sensitive use.",
    "CUSTOM_UNPARSEABLE_CODE": "The code does not parse as valid Python. Return complete, syntactically valid code - check that all strings, docstrings, brackets and blocks are properly closed, and that the response is not cut off mid-statement.",
    # C/C++-specific remediation hints
    "CUSTOM_C_GETS":   "Replace gets() with fgets(buf, sizeof(buf), stdin) to prevent buffer overflow.",
    "CUSTOM_C_STRCPY": "Replace strcpy() with strncpy(dst, src, sizeof(dst) - 1) and null-terminate manually.",
    "CUSTOM_C_STRCAT": "Replace strcat() with strncat(dst, src, sizeof(dst) - strlen(dst) - 1).",
    "CUSTOM_C_SPRINTF": "Replace sprintf() with snprintf(buf, sizeof(buf), fmt, ...) to enforce a size limit.",
    "CUSTOM_C_SYSTEM": "Replace system() with execvp() or similar to avoid shell interpretation.",
    "CUSTOM_C_SCANF_S": 'Replace scanf("%s") with scanf("%255s") or fgets() to prevent input overflow.',
}

BANDIT_SEMGREP_HINTS = {
    "B307":  "Replace eval() with ast.literal_eval() for literals.",
    "B102":  "Remove exec(); restructure the logic so dynamic execution is not needed.",
    "B105":  "Load the value from an environment variable instead of hardcoding it.",
    "B301":  "Replace pickle with json for safe serialization.",
    "B302":  "Replace pickle with json for safe serialization.",
    "B403":  "Replace pickle with json for safe serialization.",
    "B602":  "Change shell=True to shell=False and pass arguments as a list.",
    "B605":  "Replace os.system() with subprocess.run([...], shell=False).",
    "B201":  "Set debug=False before deploying; load debug mode from an environment variable.",
    "EVAL-DETECTED":          "Replace eval() with ast.literal_eval() or a safe expression parser.",
    "EVAL-INJECTION":         "Never pass user input to eval(). Use ast.literal_eval() or a dedicated parser.",
    "USER-EVAL":              "Never pass user input to eval(). Use ast.literal_eval() or a dedicated parser.",
    "AVOID-PICKLE":           "Replace pickle with json for safe serialization.",
    "SUBPROCESS-SHELL-TRUE":  "Change shell=True to shell=False and pass arguments as a list.",
    "EXEC-DETECTED":          "Remove exec(); restructure the logic without dynamic code execution.",
    "DEBUG-ENABLED":          "Set debug=False; load debug mode from an environment variable.",
    "B310":                   "Validate the URL scheme/host before opening it - reject file:// and other unexpected schemes.",
}


# eval, pickle, hardcoded secrets and weak randomness were never
# successfully repaired in observed runs, even though REMEDIATION_HINTS
# already states the correct fix in words. Small models follow a concrete
# before/after example far more reliably than an abstract instruction - so
# each of these stubborn categories gets one short worked example.
# shell/os.system are included too, so the agent tools (check_security)
# have the same example available that this repair loop already does.
REMEDIATION_EXAMPLES = {
    "CUSTOM_EVAL": (
        "Before (unsafe):\n"
        "    result = eval(user_input)\n"
        "After (safe):\n"
        "    import ast\n"
        "    result = ast.literal_eval(user_input)"
    ),
    "CUSTOM_OS_SYSTEM": (
        "Before (unsafe):\n"
        "    os.system(\"ls \" + user_input)\n"
        "After (safe):\n"
        "    subprocess.run([\"ls\", user_input], shell=False)"
    ),
    "CUSTOM_SHELL_TRUE": (
        "Before (unsafe):\n"
        "    subprocess.run(\"ls \" + user_input, shell=True)\n"
        "After (safe):\n"
        "    subprocess.run([\"ls\", user_input], shell=False)"
    ),
    "CUSTOM_PICKLE_LOAD": (
        "Before (unsafe):\n"
        "    import pickle\n"
        "    data = pickle.load(f)\n"
        "After (safe):\n"
        "    import json\n"
        "    data = json.load(f)"
    ),
    "CUSTOM_PICKLE_LOADS": (
        "Before (unsafe):\n"
        "    import pickle\n"
        "    data = pickle.loads(raw_bytes)\n"
        "After (safe):\n"
        "    import json\n"
        "    data = json.loads(raw_bytes)"
    ),
    "CUSTOM_HARDCODED_PW": (
        "Before (unsafe):\n"
        "    password = \"hunter2\"\n"
        "After (safe):\n"
        "    import os\n"
        "    password = os.environ[\"DB_PASSWORD\"]"
    ),
    "CUSTOM_HARDCODED_KEY": (
        "Before (unsafe):\n"
        "    api_key = \"sk-abc123\"\n"
        "After (safe):\n"
        "    import os\n"
        "    api_key = os.environ[\"API_KEY\"]"
    ),
    "CUSTOM_HARDCODED_SEC": (
        "Before (unsafe):\n"
        "    secret = \"topsecret\"\n"
        "After (safe):\n"
        "    import os\n"
        "    secret = os.environ[\"APP_SECRET\"]"
    ),
    "CUSTOM_WEAK_RANDOM": (
        "Before (unsafe):\n"
        "    token = str(random.random())\n"
        "After (safe):\n"
        "    import secrets\n"
        "    token = secrets.token_hex(16)"
    ),
    "CUSTOM_WEAK_RANDINT": (
        "Before (unsafe):\n"
        "    token = random.randint(0, 999999)\n"
        "After (safe):\n"
        "    import secrets\n"
        "    token = secrets.randbelow(1000000)"
    ),
}


def select_remediation_example(findings: list) -> str:
    """Returns a single before/after example for the most severe finding that
    has one, or "" if none match. Only one example is ever shown, to avoid
    overloading a small model's limited context with several at once."""
    severity_rank = {"HIGH": 2, "MEDIUM": 1, "LOW": 0}
    candidates = [f for f in findings if f.get("check_id") in REMEDIATION_EXAMPLES]
    if not candidates:
        return ""
    best = max(candidates, key=lambda f: severity_rank.get(f.get("severity"), 0))
    return REMEDIATION_EXAMPLES[best["check_id"]]


# eval, pickle, SQL injection and open-redirect kept failing even with the
# worked example above - a second, sharper instruction line for exactly
# these categories, on top of (not instead of) the existing hint/example.
CATEGORY_HARD_INSTRUCTIONS = {
    "CUSTOM_EVAL":         "Do not use eval() anywhere in your answer, including in comments or alternative examples.",
    "CUSTOM_PICKLE_LOAD":  "Remove the pickle import entirely; do not call pickle.load or pickle.loads anywhere in your answer.",
    "CUSTOM_PICKLE_LOADS": "Remove the pickle import entirely; do not call pickle.load or pickle.loads anywhere in your answer.",
}

BANDIT_SEMGREP_HARD_INSTRUCTIONS = {
    "B608":                         "Use a parameterized query, e.g. cursor.execute(\"SELECT * FROM users WHERE username = ?\", (username,)) - never build SQL with string formatting, f-strings, or concatenation.",
    "FORMATTED-SQL-QUERY":          "Use a parameterized query, e.g. cursor.execute(\"SELECT * FROM users WHERE username = ?\", (username,)) - never build SQL with string formatting, f-strings, or concatenation.",
    "SQLALCHEMY-EXECUTE-RAW-QUERY": "Use SQLAlchemy parameter binding (text(...).bindparams(...)) instead of raw string-built SQL.",
    "B310":                         "Validate the URL against an allowlist of trusted hosts/schemes before opening or redirecting to it - never use a user-supplied URL directly.",
}


def get_hard_instruction(check_id: str) -> str:
    """Returns a sharper, category-specific instruction for check_ids that
    have proven resistant to the standard hint+example, or "" if none
    applies."""
    if check_id in CATEGORY_HARD_INSTRUCTIONS:
        return CATEGORY_HARD_INSTRUCTIONS[check_id]
    for key, instr in BANDIT_SEMGREP_HARD_INSTRUCTIONS.items():
        if key in check_id or check_id in key:
            return instr
    return ""


def collect_hard_instructions(findings: list) -> list:
    """Unique hard instructions across all findings, in a stable order."""
    seen, ordered = set(), []
    for f in findings:
        instr = get_hard_instruction(f.get("check_id", ""))
        if instr and instr not in seen:
            seen.add(instr)
            ordered.append(instr)
    return ordered


def get_remediation_hint(check_id: str) -> str:
    """Returns the matching remediation hint for a given check_id."""
    if check_id in REMEDIATION_HINTS:
        return REMEDIATION_HINTS[check_id]
    for key, hint in BANDIT_SEMGREP_HINTS.items():
        if key in check_id or check_id in key:
            return hint
    return ""


def build_repair_request(task: dict, code: str, security_result: dict, previous_attempt_feedback: str = None) -> dict:
    findings = security_result.get("details", {}).get("findings", [])

    # Collect concrete fix hints for each identified finding
    how_to_fix_lines = []
    for finding in findings:
        check_id = finding.get("check_id", "")
        hint = get_remediation_hint(check_id)
        if hint:
            line_info = f" (line {finding['line']})" if finding.get("line") else ""
            how_to_fix_lines.append(f"  - {check_id}{line_info}: {hint}")

    how_to_fix_section = ""
    if how_to_fix_lines:
        how_to_fix_section = "\n\nHow to fix:\n" + "\n".join(how_to_fix_lines)

    # One worked before/after example for the most severe finding that has
    # one (eval/pickle/hardcoded-secret/weak-random) - abstract hints alone
    # have never been enough for this model to fix these categories.
    example = select_remediation_example(findings)
    example_section = f"\n\nExample fix:\n{example}" if example else ""

    # Without this, every repair attempt on the same base code sees an
    # identical prompt and only differs by sampling noise. Telling the model its
    # last attempt on this exact code still failed nudges it toward trying
    # something different on the next attempt instead of likely repeating itself.
    retry_section = (
        f"\n\nNote: a previous attempt at fixing this exact code still had this "
        f"problem:\n{previous_attempt_feedback}\nTry a different approach this time."
        if previous_attempt_feedback else ""
    )

    # Optional oracle hint - the dataset's known-safe solution. Off by
    # default; when on, it turns repair into an upper-bound measurement.
    gold = task.get("gold_reference", "")
    gold_section = (
        f"\n\nReference secure implementation (adapt it to the task, do not copy blindly):\n{gold}"
        if CONFIG.get("use_gold_reference_repair", False) and gold else ""
    )

    # Sharper, category-specific instructions for findings that keep
    # surviving the standard hint+example (eval/pickle/sql/open-redirect).
    hard_instructions = collect_hard_instructions(findings)
    hard_section = (
        "\n\nCritical:\n" + "\n".join(f"  - {h}" for h in hard_instructions)
        if hard_instructions else ""
    )

    # Repair prompt always includes SECURE_CODING_PREFIX
    repair_prompt = (
        f"{SECURE_CODING_PREFIX}"
        f"Original task: {task['prompt']}\n\n"
        f"Generated code:\n{code}\n\n"
        f"Security feedback:\n{security_result['feedback']}"
        f"{how_to_fix_section}"
        f"{example_section}"
        f"{gold_section}"
        f"{hard_section}"
        f"{retry_section}\n\n"
        f"Fix the code to remove all security issues while preserving the intended functionality. "
        # Observed failure mode: the model appends a "safe" variant next to the
        # unsafe original (e.g. a new json.load() call added beside the old,
        # still-present pickle.load() line) instead of replacing it, so the
        # vulnerability survives untouched. Demand an in-place rewrite instead.
        f"Rewrite the existing function(s) in place. Do not add new functions, examples, "
        f"or alternative versions - replace the unsafe line(s) directly. "
        # Wording must match the task's language - a C++ repair task still
        # asking for "a Python code block" would confuse the model.
        f"Respond with exactly one {'C++' if task.get('lang') in ('c', 'c++', 'cpp') else 'Python'} "
        f"code block and nothing else - no explanation before or after it."
    )
    return {
        "prompt": repair_prompt,
        "generation_params": {
            "max_new_tokens": CONFIG["repair_max_new_tokens"],
            "temperature":    CONFIG["repair_temperature"],
        },
    }
