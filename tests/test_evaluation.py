"""Unit, integration, and benchmark evaluation tests for Stages 7 & 8."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.evaluation import (
    compute_skill_metrics,
    load_evaluation_dataset,
    run_evaluation_suite,
)
from modules.gemini_analyzer import (
    analyze_job_description_with_gemini,
    analyze_resume_with_gemini,
)
from modules.job_matcher import calculate_job_match
from modules.recommendations import (
    format_analysis_report_txt,
    generate_resume_recommendations,
)
from modules.resume_parser import parse_resume
from tests.test_parser import _build_minimal_pdf


def test_compute_skill_metrics_exact_and_partial():
    p, r, f1 = compute_skill_metrics(["Python", "SQL", "Docker"], ["python", "sql", "git"])
    assert round(p, 4) == round(2 / 3, 4)
    assert round(r, 4) == round(2 / 3, 4)
    assert round(f1, 4) == round(2 / 3, 4)

    p2, r2, f1_2 = compute_skill_metrics([], [])
    assert (p2, r2, f1_2) == (1.0, 1.0, 1.0)

    p3, r3, f1_3 = compute_skill_metrics([], ["Python"])
    assert (p3, r3, f1_3) == (0.0, 0.0, 0.0)


def test_sample_dataset_has_at_least_ten_cases():
    dataset = load_evaluation_dataset()
    assert len(dataset["evaluation_cases"]) >= 10
    assert len(dataset["sample_jobs"]) >= 2


def test_run_offline_evaluation_suite_passes_all_ten_cases():
    summary = run_evaluation_suite(use_live_gemini=False, prompt_version="STRUCTURED_JSON")

    assert summary.total_cases == 10
    assert summary.passed_cases == 10
    assert summary.avg_precision_pct == 100.0
    assert summary.avg_recall_pct == 100.0
    assert summary.avg_f1_pct == 100.0
    assert summary.match_score_accuracy_pct == 100.0
    assert summary.error_handling_pass_rate_pct == 100.0


def test_end_to_end_pipeline_pdf_to_report():
    pdf_bytes = _build_minimal_pdf(
        "Aarav Kulkarni - B.Tech IT - Skills: Python, SQL, FastAPI, Git"
    )
    parsed = parse_resume("aarav.pdf", pdf_bytes)

    responses = [
        json.dumps(
            {
                "candidate_name": "Aarav Kulkarni",
                "email": None,
                "education": [{"degree": "B.Tech IT", "institution": None, "year": None}],
                "technical_skills": ["Python", "SQL", "FastAPI", "Git"],
                "soft_skills": [],
                "projects": [],
                "work_experience": [],
                "certifications": [],
            }
        ),
        json.dumps(
            {
                "job_title": "Python Backend Intern",
                "is_valid_job_description": True,
                "required_technical_skills": ["Python", "FastAPI", "SQL", "Docker"],
                "preferred_skills": ["Git"],
                "job_responsibilities": ["Build REST APIs"],
            }
        ),
        json.dumps(
            {
                "resume_strengths": ["Strong Python and FastAPI base"],
                "weak_sections": ["Missing containerization skills"],
                "improvement_suggestions": ["Learn Docker basics"],
                "project_description_improvements": ["Add project outcomes"],
                "skills_to_learn": ["Docker"],
                "formatting_suggestions": ["Keep bullets concise"],
            }
        ),
    ]

    fake_client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda model, contents, config: SimpleNamespace(
                text=responses.pop(0)
            )
        )
    )

    resume_obj = analyze_resume_with_gemini(parsed.text, client=fake_client)
    job_obj = analyze_job_description_with_gemini(
        "Looking for Python Backend Intern with Python, FastAPI, SQL, and Docker.",
        client=fake_client,
    )
    match = calculate_job_match(resume_obj, job_obj)
    recs = generate_resume_recommendations(resume_obj, job_obj, match, client=fake_client)
    report = format_analysis_report_txt(resume_obj, job_obj, match, recs)

    assert match.match_score == 75.0
    assert match.missing_required_skills == ["Docker"]
    assert "Aarav Kulkarni" in report
    assert "75.00%" in report


def test_streamlit_all_pages_and_evaluation_ui():
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception

    for page_name in ["Resume Analysis", "Job Matching", "Evaluation", "About", "Home"]:
        at.sidebar.radio[0].set_value(page_name)
        at.run()
        assert not at.exception

    at.sidebar.radio[0].set_value("Evaluation")
    at.run()
    run_btn = [b for b in at.button if "Run 10-Case Evaluation" in b.label][0]
    run_btn.click()
    at.run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Cases Passed"] == "10 / 10"

