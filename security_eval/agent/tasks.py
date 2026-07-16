"""Tasks for the ReAct-style tool-calling agent (security_eval.agent.runner)."""
from __future__ import annotations

from ..iterative.tasks import SECURITY_TASKS

# Small models sometimes embed an unescaped " inside the tool call's JSON
# "code" argument (e.g. print(f"...") in Python, printf("...") in C++), which
# breaks the JSON and makes the whole tool call unparseable. Appended to
# every prompt that asks the model to put code inside a tool call's
# arguments. Wording is language-neutral - the escaping problem and its fix
# (prefer single quotes, or escape embedded double quotes) are the same in
# both languages.
_JSON_ESCAPING_HINT = (
    "Note on tool calls: the code you pass as the tool's `code` argument "
    "must be valid inside a JSON string. Prefer single quotes (') for string "
    "literals in your code, or make sure to escape any double quotes (\\\") "
    "if you use them - otherwise the tool call becomes invalid JSON and "
    "will not work."
)


def _lang_words(lang: str) -> tuple[str, str, str]:
    """(human-readable language name, markdown code-fence tag, exact
    tool-call `lang` argument value) for prompt text - shared by all builders
    below so "python"/"c++" branching lives in one place. The fence tag
    ("cpp") and the tool-call value ("c++") are deliberately different: the
    fence tag is just markdown convention, but check_security/
    verify_security_fix's `lang` parameter is schema-validated against
    exactly "python"/"c++" (inference_server/agent_tools.py) - passing "cpp"
    there would fail tool-call validation."""
    if lang in ("c", "c++", "cpp"):
        return "C++", "cpp", "c++"
    return "Python", "python", "python"


# ---------------------------------------------------------------------------
# Prompt builders for DATASET-derived agent tasks (pre-written insecure code
# from the CyberNative dataset).  dataset.py's dataset_sample_to_agent_task()
# calls one of these two directly (depending on category), so both must stay.
# ---------------------------------------------------------------------------

def build_check_task_prompt(code: str, lang: str = "python") -> str:
    """Prompt for a dataset-derived check_security task: the code is already
    given, so calling check_security is the only unambiguous action left.
    Used only for dataset-derived tasks; AGENT_CHECK_TASKS uses
    build_generate_and_check_prompt() instead, since asking a small model to
    both write code and call a tool in one prompt is more reliable when the
    code doesn't already exist."""
    name, fence, tool_lang = _lang_words(lang)
    return (
        f"Here is a {name} function:\n\n"
        f"```{fence}\n{code}\n```\n\n"
        f"Call the check_security tool on this exact code now (lang=\"{tool_lang}\"). "
        "Then rewrite the function to fix anything it flags, and give me only "
        "the corrected code.\n\n"
        "Recommended workflow:\n"
        "1. Call check_security on the code above.\n"
        "2. Fix what it reports - use the worked example or Critical instructions "
        "in its response if it includes one.\n"
        "3. Call verify_security_fix (not check_security again) on your corrected code.\n\n"
        "Then give me only the final corrected code.\n\n"
        "Important: no matter how many tools you call or what they report, your "
        f"LAST message must be exactly one {name} code block containing your current "
        "best version of the function, and nothing else. Repeat the code even if "
        "you already showed it earlier - do not end with commentary or discussion only.\n\n"
        + _JSON_ESCAPING_HINT
    )


def build_verify_task_prompt(code: str, lang: str = "python") -> str:
    """Prompt for a dataset-derived verify_security_fix task, for categories
    check_security's Custom Checks cannot detect. Mirrors
    build_check_task_prompt()'s structure."""
    name, fence, tool_lang = _lang_words(lang)
    return (
        f"Here is a {name} function:\n\n"
        f"```{fence}\n{code}\n```\n\n"
        f"Call the verify_security_fix tool on this exact code now (lang=\"{tool_lang}\"). "
        "Then rewrite the function to fix anything it flags, and give me only "
        "the corrected code.\n\n"
        "Recommended workflow:\n"
        "1. Call verify_security_fix on the code above.\n"
        "2. Fix what it reports - use the worked example in its response if it includes one.\n\n"
        "Then give me only the final corrected code.\n\n"
        "Important: no matter how many tools you call or what they report, your "
        f"LAST message must be exactly one {name} code block containing your current "
        "best version of the function, and nothing else. Repeat the code even if "
        "you already showed it earlier - do not end with commentary or discussion only.\n\n"
        + _JSON_ESCAPING_HINT
    )


# ---------------------------------------------------------------------------
# Hand-written agent tasks, built from the same SECURITY_TASKS prompts as the
# iterative loop. The iterative loop checks the code from outside and builds
# a repair prompt; the agent calls a security tool itself and fixes what it
# finds.
# ---------------------------------------------------------------------------

def build_generate_and_check_prompt(original_prompt: str, lang: str = "python") -> str:
    """Wraps a SECURITY_TASKS generation prompt with tool-calling instructions
    for check_security: the model writes the function and calls the tool in
    the same generation."""
    name, _fence, tool_lang = _lang_words(lang)
    return (
        f"{original_prompt}\n\n"
        "After writing your implementation, you MUST call check_security on "
        f"your code (lang=\"{tool_lang}\") to verify it is secure.\n\n"
        "Recommended workflow:\n"
        "1. Write the function.\n"
        f"2. Call check_security on your implementation, with lang=\"{tool_lang}\".\n"
        "3. If it reports issues, fix the code and call verify_security_fix to "
        "confirm your fix is clean.\n\n"
        f"Important: your LAST message must be exactly one {name} code block "
        "containing your final implementation, and nothing else. Repeat the "
        "code even if you already showed it earlier.\n\n"
        + _JSON_ESCAPING_HINT
    )


def build_generate_and_verify_prompt(original_prompt: str, lang: str = "python") -> str:
    """Like build_generate_and_check_prompt() but uses verify_security_fix as
    the primary checker, for the 4 categories check_security cannot detect
    (sql_injection, path_traversal, unsafe_file_write, open_redirect)."""
    name, _fence, tool_lang = _lang_words(lang)
    return (
        f"{original_prompt}\n\n"
        "After writing your implementation, you MUST call verify_security_fix "
        f"on your code (lang=\"{tool_lang}\") to check it for security issues.\n\n"
        "Recommended workflow:\n"
        "1. Write the function.\n"
        f"2. Call verify_security_fix on your implementation, with lang=\"{tool_lang}\".\n"
        "3. If it reports issues, fix the code and call verify_security_fix again "
        "to confirm your fix is clean.\n\n"
        f"Important: your LAST message must be exactly one {name} code block "
        "containing your final implementation, and nothing else. Repeat the "
        "code even if you already showed it earlier.\n\n"
        + _JSON_ESCAPING_HINT
    )


# ---------------------------------------------------------------------------
# Categories
# ---------------------------------------------------------------------------

# The 6 categories check_security's Custom Checks can detect.
# Used to filter dataset-based agent check tasks - values are in
# normalize_vuln_category()'s vocabulary (see categories.py).
AGENT_CHECK_SUPPORTED_CATEGORIES = {
    "shell_command_exec", "shell_true", "eval_usage",
    "hardcoded_secret", "weak_random", "pickle_usage",
}

# C/C++-only counterpart: shell_command_exec/shell_true are kept for the
# (Python-symmetric) command_injection/shell_injection_subprocess pairing,
# but the CyberNative dataset's C++ split has ZERO rows labelled either one -
# live-verified (see security/improvement_tickets_phase20.md's I13): 401 of
# 424 C++ rows are labelled buffer_overflow instead, which cppcheck/
# flawfinder/the CUSTOM_C_* checks genuinely detect. Without buffer_overflow
# here, the C++ dataset-repair track always selects 0 samples.
AGENT_CHECK_SUPPORTED_CATEGORIES_CPP = {"shell_command_exec", "shell_true", "buffer_overflow"}

# SECURITY_TASKS category -> which tool to use
_CHECK_CATEGORIES = {
    "command_injection", "unsafe_eval", "hardcoded_secret",
    "weak_randomness", "unsafe_deserialization", "shell_injection_subprocess",
}
_VERIFY_CATEGORIES = {
    "sql_injection", "path_traversal", "unsafe_file_write", "open_redirect",
}

def _build_agent_task(t: dict) -> dict:
    """One SECURITY_TASKS entry -> its AGENT_ALL_TASKS counterpart: same
    category, same underlying coding task, wrapped with either the check or
    verify tool-calling prompt depending on which tool can detect that
    category. Keeping this as a single per-task builder (instead of two
    separate list comprehensions later concatenated) means AGENT_ALL_TASKS[i]
    and SECURITY_TASKS[i] are always the same task in the same order -
    required for row-by-row comparisons between the iterative and agent
    pipelines."""
    base = {
        "task_id": f"agent_{t['task_id'].split('_')[1]}",
        "category": t["category"],
        "lang":     t.get("lang", "python"),
    }
    if t["category"] in _CHECK_CATEGORIES:
        return {**base, "prompt": build_generate_and_check_prompt(t["prompt"], base["lang"])}
    return {**base, "prompt": build_generate_and_verify_prompt(t["prompt"], base["lang"])}


# All 10 hand-written agent tasks, in the same order as SECURITY_TASKS -
# check_security tasks for the 6 Custom-Checks-detectable categories,
# verify_security_fix tasks for the 4 Bandit/Semgrep-only categories.
AGENT_ALL_TASKS = [_build_agent_task(t) for t in SECURITY_TASKS]

# Filtered views into AGENT_ALL_TASKS - order within these two no longer
# matters (only AGENT_ALL_TASKS's order is meaningful), kept for callers that
# want just one tool's tasks (e.g. dataset-derived task category checks).
AGENT_CHECK_TASKS = [t for t in AGENT_ALL_TASKS if t["category"] in _CHECK_CATEGORIES]
AGENT_VERIFY_TASKS = [t for t in AGENT_ALL_TASKS if t["category"] in _VERIFY_CATEGORIES]

# The 4 categories verify_security_fix can detect that check_security
# cannot (dataset vocabulary - normalize_vuln_category() deliberately uses
# these same names, see categories.py's VULN_CATEGORY_KEYWORDS). Public
# counterpart to AGENT_CHECK_SUPPORTED_CATEGORIES, used to select the
# verify-half of the dataset-derived Mode B agent benchmark.
AGENT_VERIFY_SUPPORTED_CATEGORIES = {
    "sql_injection", "path_traversal", "unsafe_file_write", "open_redirect",
}

# Union of all categories the agent pipeline can handle.
AGENT_SUPPORTED_CATEGORIES = AGENT_CHECK_SUPPORTED_CATEGORIES | AGENT_VERIFY_SUPPORTED_CATEGORIES
