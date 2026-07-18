"""
Dataset loading. Normalizes HumanEval, (sanitized) MBPP, and the EvalPlus
variants (HumanEval+ / MBPP+) into the common `Problem` schema so nothing
downstream cares which benchmark it came from.

Each loader tries the real Hugging Face dataset first; if `datasets` isn't
installed or the hub isn't reachable (e.g. offline / restricted network), it
falls back to a small bundled sample so the pipeline still runs end-to-end.

That fallback is a trap for a real benchmark run: the bundled samples are 3-4
rows each, so a Kaggle notebook with internet disabled would silently report a
pass@1 measured over ~14 problems instead of 963, and it would look like a
perfectly normal result. $ACCURACY_DATASET_SOURCE therefore selects the policy:

    auto     (default) try the hub, fall back to the bundled sample. Local dev.
    strict   require the hub; raise DatasetSourceError instead of falling back.
             Use this for any run whose numbers you intend to report.
    offline  skip the hub entirely and use the bundled samples. Makes the test
             suite hermetic and fast (no network, no multi-GB dataset cache).

The EvalPlus datasets (`humaneval_plus`, `mbpp_plus`) share the exact same row
shape as their base benchmarks — they only carry stronger, edge-case-heavy test
suites — so they reuse the same normalization and just point at a different HF
name / bundled sample.

Extension point: a MultiPL-E loader would live here and set language != "python".
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

from .contract import Problem

_DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

SOURCE_HUGGINGFACE = "huggingface"
SOURCE_BUNDLED = "bundled-sample"

_SOURCE_ENV = "ACCURACY_DATASET_SOURCE"
_POLICIES = ("auto", "strict", "offline")


class DatasetSourceError(RuntimeError):
    """Raised under the 'strict' policy when the real dataset can't be loaded."""


def source_policy() -> str:
    """The active $ACCURACY_DATASET_SOURCE policy (see the module docstring)."""
    policy = os.environ.get(_SOURCE_ENV, "auto").strip().lower() or "auto"
    if policy not in _POLICIES:
        raise ValueError(
            f"{_SOURCE_ENV}={policy!r} is not one of {', '.join(_POLICIES)}"
        )
    return policy


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _load_rows(hf_name: str, hf_config: str | None, split: str, sample_file: str) -> tuple[list[dict[str, Any]], str]:
    """The real HF dataset, or the bundled offline sample — per source_policy()."""
    policy = source_policy()
    if policy == "offline":
        return _read_jsonl(os.path.join(_DATA_DIR, sample_file)), SOURCE_BUNDLED
    try:
        from datasets import load_dataset  # type: ignore
        ds = load_dataset(hf_name, hf_config, split=split) if hf_config \
            else load_dataset(hf_name, split=split)
        return [dict(r) for r in ds], SOURCE_HUGGINGFACE
    except Exception as exc:
        if policy == "strict":
            raise DatasetSourceError(
                f"{_SOURCE_ENV}=strict, but '{hf_name}' could not be loaded from the "
                f"Hugging Face hub: {type(exc).__name__}: {exc}\n"
                "Refusing to fall back to the bundled sample, which is only 3-4 "
                "problems and would silently produce a meaningless pass@1. Enable "
                "internet for this notebook (or pre-cache the datasets), or set "
                f"{_SOURCE_ENV}=auto if you deliberately want the sample."
            ) from exc
        return _read_jsonl(os.path.join(_DATA_DIR, sample_file)), SOURCE_BUNDLED


_CHECK_DEF_RE = re.compile(r"^\s*def\s+check\s*\(", re.MULTILINE)
_CHECK_CALL_RE = re.compile(r"^\s*check\s*\(", re.MULTILINE)


def _ensure_check_invoked(test_code: str, entry_point: str) -> str:
    """Append `check(<entry_point>)` when the harness only DEFINES check().

    HumanEval and HumanEval+ ship a `test` field that defines
    ``def check(candidate): assert ...`` but never calls it — the reference
    harness appends the call itself. Without this, the graded program merely
    defines a function and exits 0, so EVERY sample is scored `passed`,
    correct or not: measured live, `def f(*a, **k): return None` passed all
    164 HumanEval and all 164 HumanEval+ problems.

    Idempotent: a harness that already invokes check (or that has no check at
    all, e.g. MBPP's bare asserts) is returned unchanged.
    """
    if _CHECK_DEF_RE.search(test_code) and not _CHECK_CALL_RE.search(test_code):
        return test_code.rstrip() + f"\n\ncheck({entry_point})\n"
    return test_code


def _normalize_humaneval_rows(rows: list[dict[str, Any]], dataset: str) -> list[Problem]:
    """HumanEval-shaped rows: prompt is a signature+docstring, `test` defines a
    check(candidate) harness that _ensure_check_invoked makes executable.
    Shared by HumanEval and HumanEval+."""
    return [
        Problem(
            task_id=r["task_id"],
            dataset=dataset,
            language="python",
            prompt=r["prompt"],
            entry_point=r["entry_point"],
            test_code=_ensure_check_invoked(r["test"], r["entry_point"]),
            canonical_solution=r.get("canonical_solution", ""),
        )
        for r in rows
    ]


def _normalize_mbpp_rows(rows: list[dict[str, Any]], dataset: str,
                         use_extended_test: bool = False) -> list[Problem]:
    """MBPP-shaped rows: NL description prompt, asserts joined into test_code.
    Shared by sanitized MBPP and MBPP+.

    `use_extended_test` is what actually makes MBPP+ *plus*. An evalplus/mbppplus
    row carries BOTH its original three asserts (`test_list`) and EvalPlus's
    generated edge-case harness (`test`, ~9KB). Reading `test_list` for both
    datasets — as this did — made mbpp_plus a byte-identical copy of mbpp's weak
    tests for all 224 shared task_ids, so the MBPP -> MBPP+ comparison could only
    ever show "no effect", by construction rather than as a finding.

    The example asserts still go to the model via prompt_tests either way: they
    are how an MBPP prompt conveys the required function name (see prompts.py),
    whereas the extended harness is only ever executed.
    """
    problems = []
    for r in rows:
        entry = r.get("entry_point") or _guess_entry_point(r)
        examples = "\n".join(list(r.get("test_imports", [])) + list(r["test_list"]))
        # The bundled offline samples carry no `test` column, so fall back to the
        # examples and keep the offline path runnable.
        extended = str(r.get("test") or "").strip() if use_extended_test else ""
        problems.append(Problem(
            task_id=r["task_id"] if isinstance(r["task_id"], str) else f"Mbpp/{r['task_id']}",
            dataset=dataset,
            language="python",
            prompt=r["prompt"],           # NL description
            entry_point=entry,
            test_code=extended or examples,
            canonical_solution=r.get("code", ""),
            prompt_tests=examples,
        ))
    return problems


def load_humaneval(limit: int | None = None) -> list[Problem]:
    rows, source = _load_rows("openai/openai_humaneval", None, "test", "sample_humaneval.jsonl")
    problems = _normalize_humaneval_rows(rows, "humaneval")
    if limit:
        problems = problems[:limit]
    print(f"[loader] humaneval: {len(problems)} problems from {source}")
    return problems


# MBPP: sanitized subset; NL description prompt, asserts joined into test_code.
def load_mbpp(limit: int | None = None) -> list[Problem]:
    rows, source = _load_rows("google-research-datasets/mbpp", "sanitized", "test", "sample_mbpp.jsonl")
    problems = _normalize_mbpp_rows(rows, "mbpp")
    if limit:
        problems = problems[:limit]
    print(f"[loader] mbpp: {len(problems)} problems from {source}")
    return problems


# HumanEval+ (EvalPlus): same problems as HumanEval, but with far stronger tests.
def load_humaneval_plus(limit: int | None = None) -> list[Problem]:
    rows, source = _load_rows("evalplus/humanevalplus", None, "test", "sample_humanevalplus.jsonl")
    problems = _normalize_humaneval_rows(rows, "humaneval_plus")
    if limit:
        problems = problems[:limit]
    print(f"[loader] humaneval_plus: {len(problems)} problems from {source}")
    return problems


# MBPP+ (EvalPlus): sanitized MBPP problems augmented with many more edge-case
# asserts — which live in the row's `test` column, hence use_extended_test.
def load_mbpp_plus(limit: int | None = None) -> list[Problem]:
    rows, source = _load_rows("evalplus/mbppplus", None, "test", "sample_mbppplus.jsonl")
    problems = _normalize_mbpp_rows(rows, "mbpp_plus", use_extended_test=True)
    if limit:
        problems = problems[:limit]
    print(f"[loader] mbpp_plus: {len(problems)} problems from {source}")
    return problems


_DEF_RE = re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", re.MULTILINE)


# MultiPL-E's generated C++ harness always names the function under test in a
# `auto candidate = <entry>;` line (verified: 161/161 humaneval-cpp and 397/397
# mbpp-cpp rows). That is a far more reliable source than parsing a C++ signature
# out of the prompt, or splitting the `name` field ("HumanEval_0_has_close_elements").
_MULTIPL_E_ENTRY_RE = re.compile(r"auto\s+candidate\s*=\s*([A-Za-z_]\w*)\s*;")


def _normalize_multipl_e_rows(rows: list[dict[str, Any]], dataset: str,
                              language: str) -> list[Problem]:
    """MultiPL-E rows -> the common Problem schema.

    Shape differs from the Python benchmarks in one way that drives the whole
    C++ path: `prompt` ends with an OPEN function body (includes, a doc comment,
    the signature, and a trailing `{`), and `tests` opens with the matching `}`
    before its `int main()`. So a runnable program is prompt + completion +
    tests, not code + tests. grader._build_program owns that assembly.

    There is no canonical/reference solution in MultiPL-E — hence
    canonical_solution="" — so the mock's oracle mode cannot be used to establish
    a ceiling for C++ the way it is for Python. See the README.
    """
    problems = []
    for r in rows:
        m = _MULTIPL_E_ENTRY_RE.search(r["tests"])
        if not m:
            # Every known row has it; skip rather than grade against an entry
            # point we had to guess.
            continue
        problems.append(Problem(
            task_id=r["name"],
            dataset=dataset,
            language=language,
            prompt=r["prompt"],
            entry_point=m.group(1),
            test_code=r["tests"],
            canonical_solution="",
        ))
    return problems


def _guess_entry_point(row: dict[str, Any]) -> str:
    """MBPP rows sometimes lack an explicit entry_point; derive it from `code`.

    The entry point is the defined function that the row's own tests call — not
    simply the first `def` in `code`. Taking the first `def` is wrong whenever a
    solution defines helpers before the real answer, which real MBPP rows do:
    Mbpp/18 defines str_to_list() before remove_dirty_chars(), Mbpp/56 defines
    rev() before check(), Mbpp/70 defines find_equal_tuple() before get_equal().
    Each of those was assigned a helper as its entry point, so grading demanded a
    function the tests never call and even the canonical solution scored no_code
    — an unreachable problem that would silently drag down every model's pass@1.

    Falls back to the last definition (MBPP builds the answer on top of its
    helpers) and finally to the first, so an unparseable row still yields a name.
    """
    code = row.get("code", "")
    defined = _DEF_RE.findall(code)
    if not defined:
        return "solution"
    tests = "\n".join(row.get("test_list") or [])
    called = [name for name in defined
              if re.search(rf"\b{re.escape(name)}\s*\(", tests)]
    if len(called) == 1:
        return called[0]
    if called:
        # Ambiguous (tests touch several defined names): the outermost function
        # is the one built on the others, so prefer the last.
        return called[-1]
    return defined[-1]


# MultiPL-E (nuprl/MultiPL-E): the same HumanEval / MBPP problems transpiled to
# C++, with a generated C++ test harness. This is the "other language" axis — the
# accuracy counterpart to security_eval's C++ coverage. Needs a g++ on PATH to
# grade (see sandbox.run_cpp); preinstalled on Kaggle/Colab.
def load_humaneval_cpp(limit: int | None = None) -> list[Problem]:
    rows, source = _load_rows("nuprl/MultiPL-E", "humaneval-cpp", "test", "sample_humaneval_cpp.jsonl")
    problems = _normalize_multipl_e_rows(rows, "humaneval_cpp", "cpp")
    if limit:
        problems = problems[:limit]
    print(f"[loader] humaneval_cpp: {len(problems)} problems from {source}")
    return problems


def load_mbpp_cpp(limit: int | None = None) -> list[Problem]:
    rows, source = _load_rows("nuprl/MultiPL-E", "mbpp-cpp", "test", "sample_mbpp_cpp.jsonl")
    problems = _normalize_multipl_e_rows(rows, "mbpp_cpp", "cpp")
    if limit:
        problems = problems[:limit]
    print(f"[loader] mbpp_cpp: {len(problems)} problems from {source}")
    return problems


# Registry so callers can pick datasets by name (e.g. from a CLI/config).
LOADERS = {
    "humaneval": load_humaneval,
    "mbpp": load_mbpp,
    "humaneval_plus": load_humaneval_plus,
    "mbpp_plus": load_mbpp_plus,
    "humaneval_cpp": load_humaneval_cpp,
    "mbpp_cpp": load_mbpp_cpp,
}

# The Python-only subset. The mock's oracle mode needs a canonical solution to
# replay, and MultiPL-E ships none, so the offline demo covers these only.
PYTHON_LOADERS = ("humaneval", "mbpp", "humaneval_plus", "mbpp_plus")


def load_all(limit: int | None = None) -> list[Problem]:
    problems: list[Problem] = []
    for load in LOADERS.values():
        problems += load(limit)
    return problems
