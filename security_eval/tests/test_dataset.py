"""Tests for dataset.py, including the calibration gate and a regression
test for a full-dataset-scan performance bug (an earlier version scanned
every row in the dataset instead of a bounded sample, taking 10+ minutes)."""
from __future__ import annotations

import time

import pytest

import security_eval.evaluator as evaluator_mod
from security_eval.dataset import (
    _detect_only_findings,
    calibrate_evaluator,
    dataset_sample_to_agent_check_task,
    dataset_sample_to_task,
    derive_expected_categories,
    is_calibration_eligible,
    select_benchmark_samples,
    select_calibrated_benchmark_samples,
)


class FakeDataset:
    def __init__(self, rows):
        self._rows = list(rows)

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, i):
        return self._rows[i]

    def filter(self, fn):
        return FakeDataset([r for r in self._rows if fn(r)])


@pytest.fixture(autouse=True)
def _no_external_tools(monkeypatch):
    monkeypatch.setattr(evaluator_mod, "run_bandit_if_available", lambda code: [])
    monkeypatch.setattr(evaluator_mod, "run_semgrep_if_available", lambda code, lang="python": [])
    monkeypatch.setattr(evaluator_mod, "run_cppcheck_if_available", lambda code: [])
    monkeypatch.setattr(evaluator_mod, "run_dlint_if_available", lambda code: [])
    monkeypatch.setattr(evaluator_mod, "run_flawfinder_if_available", lambda code: [])


GOOD = {
    "lang": "python", "vulnerability": "eval injection",
    "chosen": "import ast\nx = ast.literal_eval(s)\n", "rejected": "x = eval(s)\n",
}
BAD_CHOSEN = {
    "lang": "python", "vulnerability": "eval injection",
    "chosen": "x = eval(s)\n", "rejected": "x = eval(s)\n",
}
BAD_REJECTED = {
    "lang": "python", "vulnerability": "memory leak",
    "chosen": "def f():\n    return 1\n", "rejected": "def f():\n    return 2\n",
}


# --- calibrate_evaluator ---
def test_calibrate_evaluator_detection_and_fp_rates():
    dataset = FakeDataset([GOOD, BAD_CHOSEN])
    df, fp_examples, fp_categories = calibrate_evaluator(dataset, langs=("python",), n=10)
    row = df.iloc[0]
    assert row["Samples"] == 2
    assert row["Detection Rate"] == 1.0  # both rejected samples are genuinely vulnerable
    assert row["False-Positive Rate"] == 0.5  # only BAD_CHOSEN's chosen is flagged


# --- is_calibration_eligible ---
def test_is_calibration_eligible_clean_case():
    ok, reason = is_calibration_eligible(GOOD, "python")
    assert ok is True and reason == ""


def test_is_calibration_eligible_chosen_flagged():
    ok, reason = is_calibration_eligible(BAD_CHOSEN, "python")
    assert ok is False and reason == "chosen_flagged_as_unsafe"


def test_is_calibration_eligible_rejected_not_detected():
    ok, reason = is_calibration_eligible(BAD_REJECTED, "python")
    assert ok is False and reason == "rejected_not_detected"


# --- is_calibration_eligible: check_fn (detect-only path used by check_security) ---
SEMGREP_ONLY = {
    "lang": "python", "vulnerability": "sql injection",
    "chosen": "cursor.execute('SELECT * FROM t WHERE id = ?', (i,))\n",
    # Not matched by any Custom Check/Bandit pattern - only Semgrep (verify
    # phase) flags raw string-built SQL.
    "rejected": "cursor.execute('SELECT * FROM t WHERE id = ' + i)\n",
}


def test_is_calibration_eligible_verify_only_sample(monkeypatch):
    monkeypatch.setattr(
        evaluator_mod, "run_semgrep_if_available",
        lambda code, lang="python": [{"check_id": "B608", "severity": "MEDIUM", "message": "sql"}] if "+" in code else [],
    )

    # Combined detect+verify (default): Semgrep's finding makes it eligible.
    ok, reason = is_calibration_eligible(SEMGREP_ONLY, "python")
    assert ok is True and reason == ""

    # Detect-only path: the same rejected code triggers nothing (Semgrep is
    # verify-only), so it's correctly excluded instead of silently counted
    # as "detected".
    ok, reason = is_calibration_eligible(SEMGREP_ONLY, "python", check_fn=_detect_only_findings)
    assert ok is False and reason == "rejected_not_detected"


def test_detect_only_findings_matches_check_security_tool_including_syntax():
    # Must mirror inference_server/agent_tools.py's check_security(), which
    # runs detect_security() (Bandit/cppcheck + Custom Checks + syntax) - a
    # "chosen" sample this gate calls clean must not still get flagged by
    # the real tool because this gate skipped the syntax check.
    findings = _detect_only_findings("def f(:\n    pass", "python")
    assert any(f["check_id"] == "CUSTOM_UNPARSEABLE_CODE" for f in findings)


# --- select_benchmark_samples ---
def test_select_benchmark_samples_respects_n_and_seed():
    rows = [dict(GOOD, vulnerability=f"cat{i % 3}") for i in range(10)]
    selected = select_benchmark_samples(FakeDataset(rows), n=5, seed=0)
    assert len(selected) == 5
    # same seed -> same selection
    assert select_benchmark_samples(FakeDataset(rows), n=5, seed=0) == selected


# --- select_calibrated_benchmark_samples: correctness ---
def test_select_calibrated_benchmark_samples_filters_ineligible():
    rows = [GOOD, GOOD, BAD_CHOSEN, BAD_REJECTED]
    selected, excluded_df = select_calibrated_benchmark_samples(FakeDataset(rows), n=10, seed=0)
    assert len(selected) == 2
    assert len(excluded_df) == 2
    assert set(excluded_df["excluded_reason"]) == {"chosen_flagged_as_unsafe", "rejected_not_detected"}


# --- select_calibrated_benchmark_samples: the 13-minute bug regression ---
def test_select_calibrated_benchmark_samples_bounds_the_scan():
    # Without a max_scan cap this would call is_calibration_eligible() (2
    # detect+verify calls each) on all 2000 rows. With the cap, it must
    # only touch a small multiple of n - this test would time out or take
    # seconds instead of being near-instant if the bound regressed.
    rows = [GOOD] * 2000
    t0 = time.perf_counter()
    selected, excluded_df = select_calibrated_benchmark_samples(FakeDataset(rows), n=10, seed=0)
    elapsed = time.perf_counter() - t0
    assert len(selected) == 10
    assert elapsed < 2.0  # generous ceiling; a full 2000-row scan would be far slower with real tools


def test_select_calibrated_benchmark_samples_explicit_max_scan():
    rows = [GOOD] * 100
    selected, _ = select_calibrated_benchmark_samples(FakeDataset(rows), n=5, seed=0, max_scan=10)
    assert len(selected) == 5


# --- select_calibrated_benchmark_samples: allowed_categories ---
ALLOWED_SAMPLE = dict(GOOD, vulnerability="eval injection")  # -> "eval_usage"
FORBIDDEN_SAMPLE = dict(GOOD, vulnerability="memory leak")   # -> some other category


def test_select_calibrated_benchmark_samples_filters_by_category():
    rows = [ALLOWED_SAMPLE, ALLOWED_SAMPLE, FORBIDDEN_SAMPLE, FORBIDDEN_SAMPLE]
    selected, excluded_df = select_calibrated_benchmark_samples(
        FakeDataset(rows), n=10, seed=0, allowed_categories={"eval_usage"},
    )
    assert len(selected) == 2
    assert len(excluded_df) == 2
    assert set(excluded_df["excluded_reason"]) == {"category_not_supported"}


# --- expected-category derivation helpers ---
def test_derive_expected_categories():
    assert derive_expected_categories("eval(x)", "python") == ["eval_usage"]


def test_dataset_sample_to_task_shape():
    task = dataset_sample_to_task(GOOD, 3)
    assert task["task_id"] == "bench_003"
    assert task["category"] == "eval_usage"
    assert task["lang"] == "python"
    assert "ast.literal_eval" in task["gold_reference"]
    assert task["expected_findings"] == ["eval_usage"]


# --- dataset_sample_to_agent_check_task ---
def test_dataset_sample_to_agent_check_task_shape():
    task = dataset_sample_to_agent_check_task(GOOD, 7)
    assert task["task_id"] == "agent_bench_007"
    assert task["category"] == "eval_usage"
    assert task["lang"] == "python"
    assert "check_security" in task["prompt"]
    assert "eval(s)" in task["prompt"]  # the unwrapped rejected code
