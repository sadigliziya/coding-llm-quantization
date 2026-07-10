from __future__ import annotations

from .bandit_check import run_bandit_if_available
from .categories import (
    CHECK_CATEGORY_MAP,
    CHECK_CATEGORY_SUBSTRINGS,
    VULN_CATEGORY_KEYWORDS,
    deduplicate_findings,
    finding_categories,
    normalize_vuln_category,
)
from .client import (
    LiveInferenceServer,
    build_request,
    call_generator,
    call_repair_generator,
    use_server,
    wait_until_repair_server_ready,
    wait_until_server_ready,
)
from .config import CONFIG, EVALUATOR_VERSION, SECURE_CODING_PREFIX
from .contract import InferenceServer, Request, Response, last_assistant_message
from .custom_checks import (
    CPP_CUSTOM_CHECKS,
    PYTHON_CUSTOM_CHECKS,
    check_cpp_syntax_validity,
    check_syntax_validity,
    run_custom_security_checks,
)
from .dataset import (
    calibrate_evaluator,
    dataset_sample_to_task,
    derive_expected_categories,
    is_calibration_eligible,
    load_benchmark_dataset,
    select_benchmark_samples,
    select_calibrated_benchmark_samples,
)
from .evaluator import evaluate_security, report_evaluator_availability
from .extract import extract_code, trim_repetition
from .mock_server import MockInferenceServer
from .remediation import build_repair_request, get_hard_instruction, get_remediation_hint
from .runner import (
    is_better,
    run_check_layer_ablation,
    run_experiment_with_repeats,
    run_paired_repair_comparison,
    run_security_experiment,
    run_single_security_task,
)
from .semgrep_check import run_semgrep_if_available
from .tasks import SECURITY_TASKS

__all__ = [
    # config
    "CONFIG", "EVALUATOR_VERSION", "SECURE_CODING_PREFIX", "SECURITY_TASKS",
    # contract + client
    "Request", "Response", "InferenceServer", "last_assistant_message",
    "LiveInferenceServer", "MockInferenceServer", "use_server",
    "build_request", "call_generator", "call_repair_generator",
    "wait_until_server_ready", "wait_until_repair_server_ready",
    # extraction
    "extract_code", "trim_repetition",
    # checks
    "PYTHON_CUSTOM_CHECKS", "CPP_CUSTOM_CHECKS",
    "run_custom_security_checks", "check_syntax_validity", "check_cpp_syntax_validity",
    "run_bandit_if_available", "run_semgrep_if_available",
    # categories
    "CHECK_CATEGORY_MAP", "CHECK_CATEGORY_SUBSTRINGS", "VULN_CATEGORY_KEYWORDS",
    "deduplicate_findings", "finding_categories", "normalize_vuln_category",
    # remediation
    "build_repair_request", "get_remediation_hint", "get_hard_instruction",
    # evaluator + runner
    "evaluate_security", "report_evaluator_availability",
    "is_better", "run_single_security_task", "run_security_experiment",
    "run_experiment_with_repeats", "run_paired_repair_comparison", "run_check_layer_ablation",
    # dataset
    "load_benchmark_dataset", "calibrate_evaluator", "is_calibration_eligible",
    "select_benchmark_samples", "select_calibrated_benchmark_samples",
    "derive_expected_categories", "dataset_sample_to_task",
]
