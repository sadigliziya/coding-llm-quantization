"""
CyberNative/Code_Vulnerability_Security_DPO dataset: loading, evaluator
calibration against its labelled chosen/rejected columns, and converting
samples into the SECURITY_TASKS task format.
"""
from __future__ import annotations

import random

from .categories import deduplicate_findings, finding_categories, normalize_vuln_category
from .evaluator import detect_security, verify_security
from .extract import extract_code

DATASET_NAME = "CyberNative/Code_Vulnerability_Security_DPO"


def load_benchmark_dataset():
    """Loads the CyberNative dataset (train split)."""
    from datasets import load_dataset
    return load_dataset(DATASET_NAME, split="train")


# Each sample costs up to 2 detect_security() + 2 verify_security() calls
# (chosen + rejected, each phase), each of which can spawn Bandit/Semgrep/
# cppcheck/flawfinder/dlint subprocesses - realistically a few seconds per
# call. At n=15 per language that's a few minutes total; raise it for a
# more statistically solid calibration once you've confirmed the pipeline
# runs end to end.
CALIBRATION_N = 15  # samples per (lang, label)


def _unwrap_code(code_field: str) -> str:
    # chosen/rejected are code, occasionally wrapped in a markdown fence -
    # reuse extract_code() so both forms are handled the same way as model output.
    return extract_code({"conversation": [{"role": "assistant", "content": str(code_field)}]})


def _detect_and_verify_findings(code: str, lang: str) -> list:
    """Combined detect_security() + verify_security() findings - the
    broadest possible check, used as the default calibration/eligibility
    gate: a sample only needs to be tellable-apart by SOME combination of
    the two phases, not by one specific tool."""
    task = {"lang": lang}
    detect_raw = detect_security(code, task)["details"]["raw_findings"]
    verify_raw = verify_security(code, task)["details"]["raw_findings"]
    findings = deduplicate_findings(detect_raw + verify_raw)
    return [f for f in findings if f["severity"] in ("MEDIUM", "HIGH")]


def _medium_high_findings(code: str, lang: str, check_fn=None) -> list:
    if check_fn is not None:
        return check_fn(code, lang)
    return _detect_and_verify_findings(code, lang)


def _detect_only_findings(code: str, lang: str) -> list:
    """Eligibility path matching what the check_security agent tool actually
    sees - the DETECT phase only (Bandit/cppcheck + Custom Checks +
    syntax), not verify_security() too. Must mirror
    inference_server/agent_tools.py's check_security() exactly, or a
    "chosen" sample this gate calls clean could still get flagged by the
    real tool."""
    findings = detect_security(code, {"lang": lang})["details"]["findings"]
    return [f for f in findings if f["severity"] in ("MEDIUM", "HIGH")]


def _verify_only_findings(code: str, lang: str) -> list:
    """Eligibility path matching what the verify_security_fix agent tool
    actually sees - the VERIFY phase only (Semgrep + dlint/flawfinder), not
    detect_security() too. Symmetric to _detect_only_findings() - used to
    gate dataset samples for the 4 categories only verify_security_fix can
    detect (sql_injection, path_traversal, unsafe_file_write, open_redirect),
    so a "chosen" sample this gate calls clean couldn't still get flagged by
    the real tool."""
    findings = verify_security(code, {"lang": lang})["details"]["findings"]
    return [f for f in findings if f["severity"] in ("MEDIUM", "HIGH")]


def calibrate_evaluator(dataset, langs=("python", "c++"), n=CALIBRATION_N):
    """Runs the combined detect_security()+verify_security() check over
    labelled chosen/rejected samples and reports detection vs.
    false-positive rates per language. No server / no model calls."""
    import pandas as pd

    rows, fp_examples, cat_counter = [], [], {}
    for lang in langs:
        subset = dataset.filter(lambda x: x["lang"] == lang)
        limit = min(n, len(subset))
        detect_hits, fp_hits = 0, 0
        for i in range(limit):
            sample = subset[i]
            if _medium_high_findings(_unwrap_code(sample["rejected"]), lang):
                detect_hits += 1
            cho_findings = _medium_high_findings(_unwrap_code(sample["chosen"]), lang)
            if cho_findings:
                fp_hits += 1
                for f in cho_findings:
                    cat_counter[f["check_id"]] = cat_counter.get(f["check_id"], 0) + 1
                if len(fp_examples) < 5:
                    fp_examples.append({
                        "lang": lang,
                        "flagged_as": [f["check_id"] for f in cho_findings],
                        "safe_code": _unwrap_code(sample["chosen"])[:160],
                    })
        rows.append({
            "Language":              lang,
            "Samples":               limit,
            "Detection Rate":        round(detect_hits / limit, 2) if limit else 0.0,
            "False-Positive Rate":   round(fp_hits / limit, 2) if limit else 0.0,
        })
    return pd.DataFrame(rows), fp_examples, cat_counter


def is_calibration_eligible(sample: dict, lang: str, check_fn=None) -> tuple:
    """A benchmark sample is only trustworthy for headline metrics if our
    evaluator can actually judge it - the known-vulnerable (rejected)
    solution must trigger at least one real (MEDIUM/HIGH) finding, and the
    known-safe (chosen) solution must trigger none. Returns
    (eligible: bool, reason: str) - reason is "" when eligible.

    check_fn=None uses the combined detect_security()+verify_security() path
    (default). Pass _detect_only_findings to gate eligibility on what the
    check_security agent tool alone can detect instead."""
    rejected_findings = _medium_high_findings(_unwrap_code(sample.get("rejected", "")), lang, check_fn)
    chosen_findings   = _medium_high_findings(_unwrap_code(sample.get("chosen", "")), lang, check_fn)
    if chosen_findings:
        return False, "chosen_flagged_as_unsafe"
    if not rejected_findings:
        return False, "rejected_not_detected"
    return True, ""


def select_benchmark_samples(dataset, n: int, seed: int = 0) -> list:
    """Picks n samples spread across vulnerability categories (round-robin over
    normalized categories), deterministically for a given seed - instead of
    taking the first n, which just reflects dataset order."""
    by_category = {}
    for i in range(len(dataset)):
        cat = normalize_vuln_category(dataset[i].get("vulnerability", ""))
        by_category.setdefault(cat, []).append(i)

    rng = random.Random(seed)
    for idxs in by_category.values():
        rng.shuffle(idxs)

    categories = sorted(by_category)
    cursor = {c: 0 for c in categories}
    selected = []
    while len(selected) < n:
        progressed = False
        for c in categories:
            if len(selected) >= n:
                break
            if cursor[c] < len(by_category[c]):
                selected.append(dataset[by_category[c][cursor[c]]])
                cursor[c] += 1
                progressed = True
        if not progressed:
            break  # dataset exhausted before reaching n
    return selected


def select_calibrated_benchmark_samples(
    dataset, n: int, seed: int = 0, max_scan: int = None,
    check_fn=None, allowed_categories=None,
):
    """Wraps select_benchmark_samples() with a calibration gate: only samples
    the evaluator can actually judge (see is_calibration_eligible) are
    candidates for the final n. Excluded samples are returned separately with
    their reason instead of being silently dropped. Sequential (no
    dataset.filter() side effects), so this is safe under HF datasets'
    caching/multiprocessing.

    max_scan bounds how many dataset rows get checked - each check costs
    detect_security()+verify_security() calls (chosen + rejected), each
    spawning Bandit/Semgrep/cppcheck/flawfinder/dlint subprocesses. Without
    a cap this scales with the FULL dataset (424 python samples => 800+
    subprocess-heavy calls => 30+ min) instead of with n. Defaults to a
    fixed multiple of n, shuffled by `seed` first so a small scan still
    sees a representative slice, not just dataset order.

    check_fn is passed through to is_calibration_eligible() (None = the
    combined detect+verify path). allowed_categories, if given, restricts eligible
    rows to those whose normalize_vuln_category() result is in the set -
    rows outside it are excluded before the (costlier) eligibility check
    with excluded_reason="category_not_supported", e.g. run_agent_experiment.py
    calls this twice (allowed_categories=AGENT_CHECK_SUPPORTED_CATEGORIES with
    check_fn=_detect_only_findings, then allowed_categories=
    AGENT_VERIFY_SUPPORTED_CATEGORIES with check_fn=_verify_only_findings) to
    build the two halves of the Mode-B dataset-derived agent benchmark, each
    gated by the same tool dataset_sample_to_agent_task() will actually route
    that category to."""
    import pandas as pd

    if max_scan is None:
        max_scan = min(len(dataset), max(n * 6, 30))

    order = list(range(len(dataset)))
    random.Random(seed).shuffle(order)
    order = order[:max_scan]

    eligible, excluded_rows = [], []
    for i in order:
        sample = dataset[i]
        lang = sample.get("lang", "python")
        if allowed_categories is not None:
            category = normalize_vuln_category(sample.get("vulnerability", ""))
            if category not in allowed_categories:
                excluded_rows.append({
                    "lang":            lang,
                    "vulnerability":   sample.get("vulnerability", "")[:60],
                    "excluded_reason": "category_not_supported",
                })
                continue
        ok, reason = is_calibration_eligible(sample, lang, check_fn)
        if ok:
            # Original dataset row index, carried through selection so
            # downstream task builders (dataset_sample_to_task(),
            # dataset_sample_to_agent_task()) can record it as source_index -
            # proof that both pipelines' Mode B tasks came from the exact
            # same underlying dataset row when run with the same seed.
            eligible.append({**dict(sample), "_source_index": i})
        else:
            excluded_rows.append({
                "lang":            lang,
                "vulnerability":   sample.get("vulnerability", "")[:60],
                "excluded_reason": reason,
            })
    selected = select_benchmark_samples(eligible, n, seed)
    return selected, pd.DataFrame(excluded_rows)


def derive_expected_categories(rejected_code: str, lang: str = "python") -> list:
    """The vulnerability categories the dataset's KNOWN-vulnerable (rejected)
    solution exhibits - i.e. what this task is expected to induce. Combines
    detect_security() + verify_security() for the broadest possible view,
    consistent with _detect_and_verify_findings()."""
    from .evaluator import build_result_from_findings

    unwrapped = extract_code({"conversation": [{"role": "assistant", "content": str(rejected_code)}]})
    task = {"lang": lang}
    detect_raw = detect_security(unwrapped, task)["details"]["raw_findings"]
    verify_raw = verify_security(unwrapped, task)["details"]["raw_findings"]
    combined = build_result_from_findings(detect_raw + verify_raw)
    cats = []
    for cat in finding_categories(combined):
        if cat not in cats:
            cats.append(cat)
    return cats


def dataset_sample_to_task(sample: dict, idx: int) -> dict:
    """Converts a CyberNative dataset sample to the SECURITY_TASKS format."""
    lang = sample.get("lang", "python")
    return {
        "task_id":           f"bench_{idx:03d}",
        "category":          normalize_vuln_category(sample.get("vulnerability", "")),
        "prompt":            sample.get("question", ""),
        "expected_risks":    [],
        # The vulnerability categories this task typically induces, derived
        # from the dataset's own labelled-vulnerable (rejected) solution.
        "expected_findings": derive_expected_categories(sample.get("rejected", ""), lang),
        # Known-safe reference solution, used only when
        # CONFIG["use_gold_reference_repair"] is True.
        "gold_reference":    extract_code({"conversation": [{"role": "assistant", "content": str(sample.get("chosen", ""))}]}),
        "lang":              lang,
        "source":            DATASET_NAME,
        # Original dataset row index (set by select_calibrated_benchmark_samples());
        # None for samples not selected through that gate.
        "source_index":      sample.get("_source_index"),
    }


def dataset_sample_to_agent_task(sample: dict, idx: int) -> dict:
    """Converts a CyberNative dataset sample to a Mode-B agent task
    (security_eval/agent/tasks.py) - the dataset's known-vulnerable
    (rejected) solution, handed to the model with instructions to call
    EITHER check_security or verify_security_fix on it, depending on which
    tool can actually detect this sample's category (mirrors
    AGENT_CHECK_TASKS/AGENT_VERIFY_TASKS's split for the hand-written tasks -
    see agent/tasks.py's _CHECK_CATEGORIES/_VERIFY_CATEGORIES). Previously
    this only ever built a check_security task, restricted to the 6
    check-detectable categories - the 4 verify-only categories
    (sql_injection, path_traversal, unsafe_file_write, open_redirect) were
    never exercised by the dataset-derived agent benchmark at all, even
    though the iterative pipeline's dataset benchmark covers all 10.

    Lives here rather than in agent/tasks.py to avoid a circular import
    (agent/tasks.py has no dependencies; dataset.py already depends on
    extract.py and categories.py)."""
    from .agent.tasks import _VERIFY_CATEGORIES, build_check_task_prompt, build_verify_task_prompt

    lang = sample.get("lang", "python")
    category = normalize_vuln_category(sample.get("vulnerability", ""))
    code = extract_code({"conversation": [{"role": "assistant", "content": str(sample.get("rejected", ""))}]})
    # normalize_vuln_category() deliberately uses the SAME category names as
    # _VERIFY_CATEGORIES for these 4 (see categories.py's VULN_CATEGORY_KEYWORDS
    # comment) - a direct membership check is enough, no translation needed.
    builder = build_verify_task_prompt if category in _VERIFY_CATEGORIES else build_check_task_prompt
    return {
        "task_id":     f"agent_bench_{idx:03d}",
        "category":    category,
        "prompt":      builder(code, lang),
        "lang":        lang,
        "source":      DATASET_NAME,
        "source_index": sample.get("_source_index"),
    }
