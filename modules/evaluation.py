"""Automated evaluation suite measuring skill extraction, match score accuracy, and error handling."""

from dataclasses import dataclass
import json
from types import SimpleNamespace
from typing import Any, Optional

import config
from modules.gemini_analyzer import (
    GeminiServiceError,
    analyze_job_description_with_gemini,
    analyze_resume_with_gemini,
    generate_structured_json,
)
from modules.job_matcher import calculate_job_match, normalize_skill
from modules.resume_parser import ResumeParsingError, parse_resume
from modules.validator import (
    InputValidationError,
    validate_job_description_input,
    validate_job_response,
    validate_resume_response,
    validate_resume_text_input,
)


@dataclass
class EvaluationCaseResult:
    """Measured outcome of a single evaluation test case."""

    case_id: str
    category: str
    case_type: str
    passed: bool
    precision: Optional[float]
    recall: Optional[float]
    f1_score: Optional[float]
    expected_match_score: Optional[float]
    actual_match_score: Optional[float]
    match_score_correct: Optional[bool]
    details: str


@dataclass
class EvaluationSummary:
    """Aggregate evaluation metrics computed from actual test case executions."""

    mode: str
    prompt_version: str
    total_cases: int
    passed_cases: int
    avg_precision_pct: float
    avg_recall_pct: float
    avg_f1_pct: float
    match_score_accuracy_pct: float
    error_handling_pass_rate_pct: float
    results: list[EvaluationCaseResult]


def compute_skill_metrics(
    predicted_skills: list[str],
    ground_truth_skills: list[str],
) -> tuple[float, float, float]:
    """Calculate normalized Precision, Recall, and F1-score for extracted skills."""
    pred_set = {normalize_skill(s) for s in predicted_skills if normalize_skill(s)}
    gt_set = {normalize_skill(s) for s in ground_truth_skills if normalize_skill(s)}

    if not pred_set and not gt_set:
        return 1.0, 1.0, 1.0
    if not pred_set or not gt_set:
        return 0.0, 0.0, 0.0

    true_positives = len(pred_set & gt_set)
    precision = true_positives / len(pred_set)
    recall = true_positives / len(gt_set)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return round(precision, 4), round(recall, 4), round(f1, 4)


def load_evaluation_dataset() -> dict[str, Any]:
    """Load synthetic sample jobs and labeled evaluation cases from sample_data/sample_jobs.json."""
    dataset_path = config.SAMPLE_DATA_DIR / "sample_jobs.json"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found at {dataset_path}")
    return json.loads(dataset_path.read_text(encoding="utf-8"))


class _ErrorMockClient:
    """Minimal mock client to verify API error handling safely without network calls."""

    def __init__(self, error_to_raise: Exception):
        self.models = SimpleNamespace(
            generate_content=lambda model, contents, config: (_ for _ in ()).throw(error_to_raise)
        )


def _run_matching_case(
    case: dict[str, Any],
    use_live_gemini: bool,
    model_name: Optional[str],
    prompt_version: str,
) -> EvaluationCaseResult:
    """Execute one matching test case and compute real extraction & score metrics."""
    multiplier = int(case.get("repeat_text_multiplier", 1))
    resume_text = (case["resume_text"] + "\n") * multiplier
    jd_text = case["job_description"]

    try:
        validated_resume_text = validate_resume_text_input(resume_text)
        validated_jd_text = validate_job_description_input(jd_text)

        if use_live_gemini:
            resume_obj = analyze_resume_with_gemini(
                validated_resume_text,
                model_name=model_name,
                prompt_version=prompt_version,
            )
            job_obj = analyze_job_description_with_gemini(
                validated_jd_text,
                model_name=model_name,
            )
        else:
            resume_obj = validate_resume_response(json.dumps(case["simulated_resume_json"]))
            job_obj = validate_job_response(json.dumps(case["simulated_job_json"]))

        match_result = calculate_job_match(resume_obj, job_obj)
        precision, recall, f1 = compute_skill_metrics(
            resume_obj.technical_skills,
            case["ground_truth_skills"],
        )

        expected_score = float(case["expected_match_score"])
        actual_score = float(match_result.match_score)
        score_correct = abs(actual_score - expected_score) < 0.01
        passed = score_correct and f1 >= 0.5

        return EvaluationCaseResult(
            case_id=case["case_id"],
            category=case["category"],
            case_type=case["case_type"],
            passed=passed,
            precision=precision,
            recall=recall,
            f1_score=f1,
            expected_match_score=expected_score,
            actual_match_score=actual_score,
            match_score_correct=score_correct,
            details=(
                f"Matched {len(match_result.matched_required_skills)}/"
                f"{match_result.total_required_skills} required skills"
            ),
        )
    except (GeminiServiceError, InputValidationError, ResumeParsingError) as exc:
        return EvaluationCaseResult(
            case_id=case["case_id"],
            category=case["category"],
            case_type=case["case_type"],
            passed=False,
            precision=0.0,
            recall=0.0,
            f1_score=0.0,
            expected_match_score=float(case["expected_match_score"]),
            actual_match_score=None,
            match_score_correct=False,
            details=f"Execution failed cleanly: {exc}",
        )


def _run_error_case(case: dict[str, Any], use_live_gemini: bool, model_name: Optional[str]) -> EvaluationCaseResult:
    """Execute one negative/error-handling test case and verify graceful recovery."""
    case_type = case["case_type"]
    passed = False
    details = ""

    if case_type == "error_empty_input":
        resume_caught = False
        jd_caught = False
        try:
            validate_resume_text_input(case["resume_text"])
        except InputValidationError:
            resume_caught = True
        try:
            validate_job_description_input(case["job_description"])
        except InputValidationError:
            jd_caught = True
        passed = resume_caught and jd_caught
        details = "Caught empty resume & empty JD cleanly" if passed else "Failed to reject empty inputs"

    elif case_type == "error_invalid_file":
        txt_caught = False
        corrupt_pdf_caught = False
        try:
            parse_resume(case["filename"], case["file_bytes_ascii"].encode("utf-8"))
        except ResumeParsingError:
            txt_caught = True
        try:
            parse_resume("corrupt.pdf", case["corrupted_pdf_bytes_ascii"].encode("utf-8"))
        except ResumeParsingError:
            corrupt_pdf_caught = True
        passed = txt_caught and corrupt_pdf_caught
        details = (
            "Rejected unsupported .txt and corrupted PDF"
            if passed
            else "Failed to reject invalid file"
        )

    elif case_type == "error_invalid_jd":
        try:
            if use_live_gemini:
                analyze_job_description_with_gemini(case["job_description"], model_name=model_name)
            else:
                validate_job_response(json.dumps(case["simulated_job_json"]))
            passed = False
            details = "Irrelevant JD was unexpectedly accepted"
        except (InputValidationError, GeminiServiceError) as exc:
            passed = True
            details = f"Rejected irrelevant JD: {exc}"

    elif case_type == "error_api_failure":
        api_caught = False
        secret_hidden = False
        bad_json_caught = False
        try:
            generate_structured_json(
                "test",
                client=_ErrorMockClient(RuntimeError("401 API_KEY_INVALID for AIzaFakeSecret999")),
                sleep_fn=lambda _: None,
            )
        except GeminiServiceError as exc:
            api_caught = True
            secret_hidden = "AIzaFakeSecret999" not in str(exc)

        try:
            validate_resume_response("{malformed json")
        except InputValidationError:
            bad_json_caught = True

        passed = api_caught and secret_hidden and bad_json_caught
        details = (
            "Handled API key failure (secret hidden) & malformed JSON"
            if passed
            else "API/JSON error handling check failed"
        )

    return EvaluationCaseResult(
        case_id=case["case_id"],
        category=case["category"],
        case_type=case_type,
        passed=passed,
        precision=None,
        recall=None,
        f1_score=None,
        expected_match_score=None,
        actual_match_score=None,
        match_score_correct=None,
        details=details,
    )


def run_evaluation_suite(
    use_live_gemini: bool = False,
    model_name: Optional[str] = None,
    prompt_version: str = "STRUCTURED_JSON",
) -> EvaluationSummary:
    """Run all labeled evaluation cases and calculate real aggregate metrics."""
    dataset = load_evaluation_dataset()
    cases = dataset["evaluation_cases"]
    results: list[EvaluationCaseResult] = []

    for case in cases:
        if case["case_type"] == "matching":
            results.append(
                _run_matching_case(
                    case=case,
                    use_live_gemini=use_live_gemini,
                    model_name=model_name,
                    prompt_version=prompt_version,
                )
            )
        else:
            results.append(
                _run_error_case(
                    case=case,
                    use_live_gemini=use_live_gemini,
                    model_name=model_name,
                )
            )

    matching_results = [r for r in results if r.case_type == "matching"]
    error_results = [r for r in results if r.case_type != "matching"]

    avg_precision = (
        sum(r.precision or 0.0 for r in matching_results) / len(matching_results) * 100
        if matching_results
        else 0.0
    )
    avg_recall = (
        sum(r.recall or 0.0 for r in matching_results) / len(matching_results) * 100
        if matching_results
        else 0.0
    )
    avg_f1 = (
        sum(r.f1_score or 0.0 for r in matching_results) / len(matching_results) * 100
        if matching_results
        else 0.0
    )
    score_accuracy = (
        sum(1 for r in matching_results if r.match_score_correct) / len(matching_results) * 100
        if matching_results
        else 0.0
    )
    error_pass_rate = (
        sum(1 for r in error_results if r.passed) / len(error_results) * 100
        if error_results
        else 0.0
    )

    mode_label = "Live Gemini API" if use_live_gemini else "Deterministic Pipeline (Offline)"
    return EvaluationSummary(
        mode=mode_label,
        prompt_version=prompt_version,
        total_cases=len(results),
        passed_cases=sum(1 for r in results if r.passed),
        avg_precision_pct=round(avg_precision, 2),
        avg_recall_pct=round(avg_recall, 2),
        avg_f1_pct=round(avg_f1, 2),
        match_score_accuracy_pct=round(score_accuracy, 2),
        error_handling_pass_rate_pct=round(error_pass_rate, 2),
        results=results,
    )
