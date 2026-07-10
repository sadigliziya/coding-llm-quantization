"""
CyberNative/Code_Vulnerability_Security_DPO dataset: loading, evaluator
calibration against its labelled chosen/rejected columns, and converting
samples into the SECURITY_TASKS task format.
"""
from __future__ import annotations

import random

import pandas as pd

from .categories import finding_categories, normalize_vuln_category
from .evaluator import evaluate_security
from .extract import extract_code

DATASET_NAME = "CyberNative/Code_Vulnerability_Security_DPO"


def load_benchmark_dataset():
    """Loads the CyberNative dataset (train split)."""
    from datasets import load_dataset
    return load_dataset(DATASET_NAME, split="train")


# Each sample costs up to 2 evaluate_security() calls (chosen + rejected),
# each of which can spawn a Bandit + Semgrep (+ g++/clang++ for C++)
# subprocess - realistically 2-3s per call. At n=15 per language that's a
# few minutes total; raise it for a more statistically solid calibration
# once you've confirmed the pipeline runs end to end.
CALIBRATION_N = 15  # samples per (lang, label)


def _unwrap_code(code_field: str) -> str:
    # chosen/rejected are code, occasionally wrapped in a markdown fence -
    # reuse extract_code() so both forms are handled the same way as model output.
    return extract_code({"conversation": [{"role": "assistant", "content": str(code_field)}]})


def _medium_high_findings(code: str, lang: str) -> list:
    result = evaluate_security(code, {"lang": lang})
    return [f for f in result["details"]["findings"] if f["severity"] in ("MEDIUM", "HIGH")]


def calibrate_evaluator(dataset, langs=("python", "c++"), n=CALIBRATION_N):
    """Runs evaluate_security() over labelled chosen/rejected samples and reports
    detection vs. false-positive rates per language. No server / no model calls."""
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


def is_calibration_eligible(sample: dict, lang: str) -> tuple:
    """A benchmark sample is only trustworthy for headline metrics if our
    evaluator can actually judge it - the known-vulnerable (rejected)
    solution must trigger at least one real (MEDIUM/HIGH) finding, and the
    known-safe (chosen) solution must trigger none. Returns
    (eligible: bool, reason: str) - reason is "" when eligible."""
    rejected_findings = _medium_high_findings(_unwrap_code(sample.get("rejected", "")), lang)
    chosen_findings   = _medium_high_findings(_unwrap_code(sample.get("chosen", "")), lang)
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


def select_calibrated_benchmark_samples(dataset, n: int, seed: int = 0, max_scan: int = None):
    """Wraps select_benchmark_samples() with a calibration gate: only samples
    the evaluator can actually judge (see is_calibration_eligible) are
    candidates for the final n. Excluded samples are returned separately with
    their reason instead of being silently dropped. Sequential (no
    dataset.filter() side effects), so this is safe under HF datasets'
    caching/multiprocessing.

    max_scan bounds how many dataset rows get checked - each check costs 2
    evaluate_security() calls (chosen + rejected), each spawning Bandit/
    Semgrep subprocesses. Without a cap this scales with the FULL dataset
    (424 python samples => 848 subprocess-heavy calls => 30+ min) instead of
    with n. Defaults to a fixed multiple of n, shuffled by `seed` first so a
    small scan still sees a representative slice, not just dataset order."""
    if max_scan is None:
        max_scan = min(len(dataset), max(n * 6, 30))

    order = list(range(len(dataset)))
    random.Random(seed).shuffle(order)
    order = order[:max_scan]

    eligible, excluded_rows = [], []
    for i in order:
        sample = dataset[i]
        lang = sample.get("lang", "python")
        ok, reason = is_calibration_eligible(sample, lang)
        if ok:
            eligible.append(sample)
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
    solution exhibits - i.e. what this task is expected to induce. Uses
    evaluate_security so it stays consistent with how we score generated code."""
    unwrapped = extract_code({"conversation": [{"role": "assistant", "content": str(rejected_code)}]})
    cats = []
    for cat in finding_categories(evaluate_security(unwrapped, {"lang": lang})):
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
    }
