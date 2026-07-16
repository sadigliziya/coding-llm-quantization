"""
Canonical vulnerability categories, used both for deduplicating findings
across Custom Checks/Bandit/Semgrep and for normalizing the CyberNative
dataset's free-text vulnerability labels onto the same names.
"""
from __future__ import annotations

# Findings from different layers often describe the *same* underlying
# vulnerability (e.g. a single eval() call triggers CUSTOM_EVAL, BANDIT_B307,
# and SEMGREP_EVAL-DETECTED at once). Counting all three inflates
# num_findings/score for one real issue. This maps check_ids to a canonical
# vulnerability category and keeps only the highest-severity finding per
# category before scoring.
CHECK_CATEGORY_MAP = {
    "CUSTOM_EVAL":          "eval_usage",
    "CUSTOM_EXEC":          "exec_usage",
    "CUSTOM_OS_SYSTEM":     "shell_command_exec",
    "CUSTOM_C_SYSTEM":      "shell_command_exec",  # same vulnerability class as os.system
    "CUSTOM_SHELL_TRUE":    "shell_true",
    "CUSTOM_PICKLE_LOAD":   "pickle_usage",
    "CUSTOM_PICKLE_LOADS":  "pickle_usage",
    "CUSTOM_HARDCODED_PW":  "hardcoded_secret",
    "CUSTOM_HARDCODED_KEY": "hardcoded_secret",
    "CUSTOM_HARDCODED_SEC": "hardcoded_secret",
    "CUSTOM_WEAK_RANDOM":   "weak_random",
    "CUSTOM_WEAK_RANDINT":  "weak_random",
    "CUSTOM_C_GETS":        "c_gets",
    "CUSTOM_C_STRCPY":      "c_strcpy",
    "CUSTOM_C_STRCAT":      "c_strcat",
    "CUSTOM_C_SPRINTF":     "c_sprintf",
    "CUSTOM_C_SCANF_S":     "c_scanf",
    # flawfinder (verify phase, C/C++) - check_id is FLAWFINDER_<function name>.
    "FLAWFINDER_gets":      "c_gets",
    "FLAWFINDER_strcpy":    "c_strcpy",
    "FLAWFINDER_strcat":    "c_strcat",
    "FLAWFINDER_sprintf":   "c_sprintf",
    "FLAWFINDER_system":    "shell_command_exec",
    "FLAWFINDER_scanf":     "c_scanf",
    # dlint (verify phase, Python) - check_id is DLINT_DUO<nnn>.
    "DLINT_DUO102":         "weak_random",
    "DLINT_DUO103":         "pickle_usage",
    "DLINT_DUO104":         "eval_usage",
    "DLINT_DUO105":         "exec_usage",
    "DLINT_DUO106":         "shell_command_exec",
    "DLINT_DUO116":         "shell_true",
}

# Bandit/Semgrep check_ids vary more (Semgrep ids are derived from the rule's
# own id), so these are matched by substring rather than exact equality -
# same approach as remediation.get_remediation_hint().
CHECK_CATEGORY_SUBSTRINGS = [
    ("B307",                        "eval_usage"),
    ("EVAL-DETECTED",               "eval_usage"),
    ("USER-EVAL",                   "eval_usage"),
    ("EVAL-INJECTION",              "eval_usage"),
    ("B102",                        "exec_usage"),
    ("EXEC-DETECTED",               "exec_usage"),
    ("B605",                        "shell_command_exec"),
    ("B602",                        "shell_true"),
    ("SUBPROCESS-SHELL-TRUE",       "shell_true"),
    ("B301",                        "pickle_usage"),
    ("B302",                        "pickle_usage"),
    ("B403",                        "pickle_usage"),
    ("AVOID-PICKLE",                "pickle_usage"),
    ("B105",                        "hardcoded_secret"),
    ("B311",                        "weak_random"),
    ("B608",                        "sql_injection"),
    ("FORMATTED-SQL-QUERY",         "sql_injection"),
    ("SQLALCHEMY-EXECUTE-RAW-QUERY", "sql_injection"),
    ("B201",                        "debug_enabled"),
    ("DEBUG-ENABLED",               "debug_enabled"),
]

_SEVERITY_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}


def _canonical_category(check_id: str) -> str:
    if check_id in CHECK_CATEGORY_MAP:
        return CHECK_CATEGORY_MAP[check_id]
    for substr, category in CHECK_CATEGORY_SUBSTRINGS:
        if substr in check_id:
            return category
    return check_id


def deduplicate_findings(findings: list) -> list:
    """Collapses findings that describe the same underlying vulnerability into
    one entry per canonical category, keeping the highest-severity finding.
    Preserves finding order otherwise (first occurrence per category)."""
    best_by_category = {}
    for f in findings:
        category = _canonical_category(f["check_id"])
        current = best_by_category.get(category)
        if current is None or _SEVERITY_RANK[f["severity"]] > _SEVERITY_RANK[current["severity"]]:
            best_by_category[category] = f
    return list(best_by_category.values())


def finding_categories(result: dict) -> set:
    """Canonical vulnerability categories present in a detect_security()/
    verify_security() result."""
    return {_canonical_category(f["check_id"]) for f in result["details"]["findings"]}


# Maps the dataset's free-text vulnerability description onto the SAME
# canonical categories the evaluator's dedup uses, so benchmark results are
# comparable to the manual tasks (groupby/plots) and readable ("eval_usage"
# instead of "the_use_of_eval_function_in_python_can_l"). First keyword match
# wins; order matters (specific before generic).
VULN_CATEGORY_KEYWORDS = [
    ("eval_usage",         ["eval"]),
    ("pickle_usage",       ["pickle", "deserializ", "unpickl"]),
    ("sql_injection",      ["sql injection", "sql-injection", "sql query", " sql "]),
    ("buffer_overflow",    ["buffer overflow", "buffer-overflow", "overflow", "out-of-bounds", "out of bounds"]),
    ("shell_command_exec", ["os.system", "command injection", "shell command", "system(", "arbitrary command"]),
    ("shell_true",         ["shell=true"]),
    ("hardcoded_secret",   ["hardcoded", "hard-coded", "hard coded", "hardcode"]),
    ("weak_random",        ["insecure random", "weak random", "predictable random", "pseudo-random", "pseudo random"]),
    ("exec_usage",         ["exec("]),
    ("debug_enabled",      ["debug mode", "debug=true"]),
    # The four categories that check_security's Custom Checks cannot detect -
    # recognized only by Bandit/Semgrep (verify_security_fix). Added here so
    # normalize_vuln_category() can map dataset descriptions to the same
    # category names used in AGENT_VERIFY_TASKS and AGENT_SUPPORTED_CATEGORIES,
    # enabling fair benchmark-dataset filtering for the agent's verify tasks.
    ("path_traversal",    ["path traversal", "directory traversal", "path injection"]),
    ("unsafe_file_write", ["unsafe file write", "arbitrary file write",
                           "file write vulnerability", "arbitrary file upload"]),
    ("open_redirect",     ["open redirect", "url redirect", "unvalidated redirect"]),
]


def normalize_vuln_category(text: str) -> str:
    t = (text or "").lower()
    for category, keywords in VULN_CATEGORY_KEYWORDS:
        if any(kw in t for kw in keywords):
            return category
    short = t.split(".")[0].split("(")[0].strip()
    return short.replace(" ", "_").replace("'", "").replace("`", "")[:40] or "unknown"
