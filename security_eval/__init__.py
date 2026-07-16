from __future__ import annotations

from .agent.runner import run_tool_calling_experiment
from .agent.tasks import (
    AGENT_ALL_TASKS,
    AGENT_CHECK_SUPPORTED_CATEGORIES,
    AGENT_CHECK_SUPPORTED_CATEGORIES_CPP,
    AGENT_CHECK_TASKS,
    AGENT_SUPPORTED_CATEGORIES,
    AGENT_VERIFY_SUPPORTED_CATEGORIES,
    AGENT_VERIFY_TASKS,
)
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
from .contract import InferenceServer, Request, Response
from .cppcheck_check import run_cppcheck_if_available
from .custom_checks import (
    CPP_CUSTOM_CHECKS,
    PYTHON_CUSTOM_CHECKS,
    check_syntax_validity,
    run_custom_security_checks,
)
from .dlint_check import run_dlint_if_available
from .flawfinder_check import run_flawfinder_if_available
from .dataset import (
    _detect_only_findings,
    _verify_only_findings,
    calibrate_evaluator,
    dataset_sample_to_agent_task,
    dataset_sample_to_task,
    derive_expected_categories,
    is_calibration_eligible,
    load_benchmark_dataset,
    select_calibrated_benchmark_samples,
)
from .evaluator import build_result_from_findings, detect_security, report_evaluator_availability, verify_security
from .iterative.runner import (
    is_better,
    run_check_layer_ablation,
    run_dataset_repair_experiment,
    run_experiment_with_repeats,
    run_paired_repair_comparison,
    run_repair_from_initial_code,
    run_security_experiment,
    run_single_security_task,
)
from .iterative.tasks import SECURITY_TASKS
from .extract import extract_code, trim_repetition
from .mock_server import MockInferenceServer
from .remediation import build_repair_request, get_remediation_hint
from .semgrep_check import run_semgrep_if_available

__all__ = [
    # config
    "CONFIG", "EVALUATOR_VERSION", "SECURE_CODING_PREFIX", "SECURITY_TASKS",
    "AGENT_CHECK_TASKS", "AGENT_CHECK_SUPPORTED_CATEGORIES", "AGENT_CHECK_SUPPORTED_CATEGORIES_CPP",
    "AGENT_VERIFY_TASKS", "AGENT_VERIFY_SUPPORTED_CATEGORIES",
    "AGENT_SUPPORTED_CATEGORIES", "AGENT_ALL_TASKS",
    # contract + client
    "Request", "Response", "InferenceServer",
    "LiveInferenceServer", "MockInferenceServer", "use_server",
    "build_request", "call_generator", "call_repair_generator",
    "wait_until_server_ready", "wait_until_repair_server_ready",
    # extraction
    "extract_code", "trim_repetition",
    # checks
    "PYTHON_CUSTOM_CHECKS", "CPP_CUSTOM_CHECKS",
    "run_custom_security_checks", "check_syntax_validity",
    "run_bandit_if_available", "run_semgrep_if_available", "run_cppcheck_if_available",
    "run_dlint_if_available", "run_flawfinder_if_available",
    # categories
    "CHECK_CATEGORY_MAP", "CHECK_CATEGORY_SUBSTRINGS", "VULN_CATEGORY_KEYWORDS",
    "deduplicate_findings", "finding_categories", "normalize_vuln_category",
    # remediation
    "build_repair_request", "get_remediation_hint",
    # evaluator + runner
    "detect_security", "verify_security", "build_result_from_findings", "report_evaluator_availability",
    "is_better", "run_single_security_task", "run_repair_from_initial_code",
    "run_dataset_repair_experiment", "run_security_experiment",
    "run_experiment_with_repeats", "run_paired_repair_comparison", "run_check_layer_ablation",
    "run_tool_calling_experiment",
    # dataset
    "load_benchmark_dataset", "calibrate_evaluator", "is_calibration_eligible",
    "select_calibrated_benchmark_samples",
    "derive_expected_categories", "dataset_sample_to_task",
    "dataset_sample_to_agent_task", "_detect_only_findings", "_verify_only_findings",
]
