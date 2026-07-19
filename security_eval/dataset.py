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


# Samples for calibration. Raise for more statistical confidence
# once the pipeline is confirmed end-to-end; each sample costs several subprocess calls.
CALIBRATION_N = 15  # samples per (lang, label)


def _unwrap_code(code_field: str) -> str:
    # chosen/rejected are occasionally markdown-fenced; reuse extract_code() for consistency.
    return extract_code({"conversation": [{"role": "assistant", "content": str(code_field)}]})


def _detect_and_verify_findings(code: str, lang: str) -> list:
    """Combined detect+verify findings"""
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
    """Mirrors what check_security actually sees"""
    findings = detect_security(code, {"lang": lang})["details"]["findings"]
    return [f for f in findings if f["severity"] in ("MEDIUM", "HIGH")]


def _verify_only_findings(code: str, lang: str) -> list:
    """Mirrors what verify_security_fix actually sees """
    findings = verify_security(code, {"lang": lang})["details"]["findings"]
    return [f for f in findings if f["severity"] in ("MEDIUM", "HIGH")]


def calibrate_evaluator(dataset, langs=("python", "c++"), n=CALIBRATION_N):
    """Runs detect+verify over labelled chosen/rejected samples and reports
    detection vs. false-positive rates per language. No server or model calls."""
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
    """Returns (eligible, reason). A sample is eligible only if the rejected
    solution triggers at least one MEDIUM/HIGH finding and the chosen solution
    triggers none. check_fn=None uses the combined detect+verify path."""
    rejected_findings = _medium_high_findings(_unwrap_code(sample.get("rejected", "")), lang, check_fn)
    chosen_findings   = _medium_high_findings(_unwrap_code(sample.get("chosen", "")), lang, check_fn)
    if chosen_findings:
        return False, "chosen_flagged_as_unsafe"
    if not rejected_findings:
        return False, "rejected_not_detected"
    return True, ""


def select_benchmark_samples(dataset, n: int, seed: int = 0) -> list:
    """Picks n samples spread across vulnerability categories (round-robin),
    deterministically for a given seed."""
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
    """Select_benchmark_samples() with a calibration gate: only samples the
    evaluator can actually judge are candidates. Excluded rows are returned with
    their reason instead of being silently dropped.

    max_scan caps how many rows get checked, each check spawns Bandit/Semgrep/
    cppcheck/flawfinder/dlint subprocesses.
    """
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
            # _source_index records the original dataset row so both pipelines'
            # Mode B tasks can be verified to share the same rows (same seed).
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
    """Vulnerability categories the known-vulnerable (rejected) solution exhibits,
    combined detect+verify for the broadest view."""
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
        "expected_findings": derive_expected_categories(sample.get("rejected", ""), lang),
        # Used only when CONFIG["use_gold_reference_repair"] is True.
        "gold_reference":    extract_code({"conversation": [{"role": "assistant", "content": str(sample.get("chosen", ""))}]}),
        "lang":              lang,
        "source":            DATASET_NAME,
        "source_index":      sample.get("_source_index"),
    }


def dataset_sample_to_agent_task(sample: dict, idx: int) -> dict:
    """Converts a CyberNative sample to a Mode-B agent task. Routes to
    check_security or verify_security_fix based on the sample's category 
    """
    from .agent.tasks import _VERIFY_CATEGORIES, build_check_task_prompt, build_verify_task_prompt

    lang = sample.get("lang", "python")
    category = normalize_vuln_category(sample.get("vulnerability", ""))
    code = extract_code({"conversation": [{"role": "assistant", "content": str(sample.get("rejected", ""))}]})
    builder = build_verify_task_prompt if category in _VERIFY_CATEGORIES else build_check_task_prompt
    return {
        "task_id":     f"agent_bench_{idx:03d}",
        "category":    category,
        "prompt":      builder(code, lang),
        "lang":        lang,
        "source":      DATASET_NAME,
        "source_index": sample.get("_source_index"),
    }
