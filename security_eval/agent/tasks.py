"""Tasks for the ReAct-style tool-calling agent."""
from __future__ import annotations

from ..iterative.tasks import SECURITY_TASKS

# Prevents small models from breaking tool-call JSON with unescaped quotes in code.
_JSON_ESCAPING_HINT = (
    "Note on tool calls: the code you pass as the tool's `code` argument "
    "must be valid inside a JSON string. Prefer single quotes (') for string "
    "literals in your code, or make sure to escape any double quotes (\\\") "
    "if you use them - otherwise the tool call becomes invalid JSON and "
    "will not work."
)


def _lang_words(lang: str) -> tuple[str, str, str]:
    """Returns (display name, markdown fence tag, tool-call lang value).
    Note: fence tag and tool-call value differ intentionally — check_security
    and verify_security_fix validate lang as "python"/"c++", not "cpp"."""
    if lang in ("c", "c++", "cpp"):
        return "C++", "cpp", "c++"
    return "Python", "python", "python"


# Prompt builders for dataset tasks
def build_check_task_prompt(code: str, lang: str = "python") -> str:
    """For dataset tasks where the code already exists — just check and fix it.
    (Hand-written tasks use build_generate_and_check_prompt() instead, since
    asking a small model to write code AND call a tool in one go is harder.)"""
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
    """Same idea as build_check_task_prompt(), but calls verify_security_fix
    instead and for the categories check_security's Custom Checks can't catch."""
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


# Hand-written tasks. The agent calls the security tools itself instead of being driven from outside.

def build_generate_and_check_prompt(original_prompt: str, lang: str = "python") -> str:
    """Wraps a SECURITY_TASKS prompt with check_security instructions and the
    model writes the function and calls the tool in the same generation."""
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
    """Same as build_generate_and_check_prompt(), but verify_security_fix is
    the tool to call."""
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


# Categories check_security's Custom Checks can catch
AGENT_CHECK_SUPPORTED_CATEGORIES = {
    "shell_command_exec", "shell_true", "eval_usage",
    "hardcoded_secret", "weak_random", "pickle_usage",
}

# C++ counterpart. buffer_overflow dominates the CyberNative C++ split
# drop it and this track picks 0 samples.
AGENT_CHECK_SUPPORTED_CATEGORIES_CPP = {"shell_command_exec", "shell_true", "buffer_overflow"}

# Which tool each SECURITY_TASKS category maps to
_CHECK_CATEGORIES = {
    "command_injection", "unsafe_eval", "hardcoded_secret",
    "weak_randomness", "unsafe_deserialization", "shell_injection_subprocess",
}
_VERIFY_CATEGORIES = {
    "sql_injection", "path_traversal", "unsafe_file_write", "open_redirect",
}

def _build_agent_task(t: dict) -> dict:
    """Builds an agent task from a SECURITY_TASKS entry, matching the prompt
    to the right tool (check_security or verify_security_fix)."""
    base = {
        "task_id": f"agent_{t['task_id'].split('_')[1]}",
        "category": t["category"],
        "lang":     t.get("lang", "python"),
    }
    if t["category"] in _CHECK_CATEGORIES:
        return {**base, "prompt": build_generate_and_check_prompt(t["prompt"], base["lang"])}
    return {**base, "prompt": build_generate_and_verify_prompt(t["prompt"], base["lang"])}


# All 10 hand-written agent tasks, same order as SECURITY_TASKS
AGENT_ALL_TASKS = [_build_agent_task(t) for t in SECURITY_TASKS]

# Filtered views
AGENT_CHECK_TASKS = [t for t in AGENT_ALL_TASKS if t["category"] in _CHECK_CATEGORIES]
AGENT_VERIFY_TASKS = [t for t in AGENT_ALL_TASKS if t["category"] in _VERIFY_CATEGORIES]

# Categories verify_security_fix can catch but check_security can't
AGENT_VERIFY_SUPPORTED_CATEGORIES = {
    "sql_injection", "path_traversal", "unsafe_file_write", "open_redirect",
}

# Everything the agent pipeline can handle, combined.
AGENT_SUPPORTED_CATEGORIES = AGENT_CHECK_SUPPORTED_CATEGORIES | AGENT_VERIFY_SUPPORTED_CATEGORIES
