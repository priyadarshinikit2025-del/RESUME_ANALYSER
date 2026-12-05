"""Unit tests for Stage 3: Pydantic validation, prompt loading, and Gemini error handling."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.gemini_analyzer import (
    GeminiServiceError,
    analyze_job_description_with_gemini,
    analyze_resume_with_gemini,
    generate_structured_json,
    list_available_models,
    load_prompt_template,
    select_supported_model,
)
from modules.job_matcher import calculate_job_match
from modules.recommendations import (
    build_fallback_recommendations,
    format_analysis_report_txt,
    generate_resume_recommendations,
)
from modules.validator import (
    InputValidationError,
    JobDescriptionAnalysis,
    ResumeAnalysis,
    ResumeImprovements,
    validate_job_description_input,
    validate_job_response,
    validate_resume_response,
    validate_resume_text_input,
)


class _FakeModelsAPI:
    def __init__(self, responses=None, models=None):
        self._responses = list(responses or [])
        self._models = list(models or [])
        self.calls = 0

    def generate_content(self, model, contents, config):
        self.calls += 1
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(text=item)

    def list(self):
        return self._models


class _FakeClient:
    def __init__(self, responses=None, models=None):
        self.models = _FakeModelsAPI(responses=responses, models=models)


def test_validate_resume_response_valid_and_fenced_json():
    payload = {
        "candidate_name": "Ananya Verma",
        "email": None,
        "education": [{"degree": "B.Tech IT", "institution": "ABC Institute", "year": "2027"}],
        "technical_skills": ["Python", "python", "SQL", "FastAPI"],
        "soft_skills": ["Teamwork", "N/A"],
        "projects": [{"title": "Resume Parser", "description": "Built in Python", "technologies": ["Python"]}],
        "work_experience": [],
        "certifications": ["null"],
    }
    fenced = f"```json\n{json.dumps(payload)}\n```"
    result = validate_resume_response(fenced)

    assert isinstance(result, ResumeAnalysis)
    assert result.candidate_name == "Ananya Verma"
    assert result.email is None
    assert result.technical_skills == ["Python", "SQL", "FastAPI"]
    assert result.soft_skills == ["Teamwork"]
    assert result.certifications == []


def test_validate_resume_response_rejects_invalid_json():
    with pytest.raises(InputValidationError, match="not valid JSON"):
        validate_resume_response("{not valid json")


def test_validate_resume_response_rejects_empty_response():
    with pytest.raises(InputValidationError, match="empty response"):
        validate_resume_response("   ")


def test_validate_job_response_rejects_irrelevant_description():
    payload = {
        "job_title": None,
        "is_valid_job_description": False,
        "required_technical_skills": [],
        "preferred_skills": [],
        "job_responsibilities": [],
    }
    with pytest.raises(InputValidationError, match="does not look like a valid job description"):
        validate_job_response(json.dumps(payload))


def test_validate_job_description_input_errors():
    with pytest.raises(InputValidationError, match="enter a job description"):
        validate_job_description_input("   ")

    with pytest.raises(InputValidationError, match="too short"):
        validate_job_description_input("Python dev")

    with pytest.raises(InputValidationError, match="meaningful"):
        validate_job_description_input("12345 67890 !!!! @@@@ #### $$$$")


def test_validate_resume_text_input_errors():
    with pytest.raises(InputValidationError, match="empty"):
        validate_resume_text_input("")

    with pytest.raises(InputValidationError, match="too short"):
        validate_resume_text_input("Too short")


def test_load_all_prompt_versions():
    basic = load_prompt_template("resume_prompt.txt", version="BASIC")
    detailed = load_prompt_template("resume_prompt.txt", version="DETAILED")
    structured = load_prompt_template("resume_prompt.txt", version="STRUCTURED_JSON")

    assert "{resume_text}" in basic
    assert "Technical Recruiter" in detailed
    assert "REQUIRED JSON SCHEMA" in structured


def test_missing_api_key_raises_friendly_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(GeminiServiceError, match="API key is missing"):
        generate_structured_json("Hello", api_key="")


def test_transient_timeout_retries_then_succeeds():
    fake_client = _FakeClient(responses=[TimeoutError("Request timed out"), '{"ok": true}'])
    result = generate_structured_json("Test prompt", client=fake_client, sleep_fn=lambda _: None)

    assert result == '{"ok": true}'
    assert fake_client.models.calls == 2


def test_invalid_api_key_does_not_retry_and_hides_secret():
    fake_client = _FakeClient(responses=[RuntimeError("401 API_KEY_INVALID for AIzaFakeSecret123")])
    with pytest.raises(GeminiServiceError, match="invalid or unauthorized") as exc_info:
        generate_structured_json("Test prompt", client=fake_client, sleep_fn=lambda _: None)

    assert "AIzaFakeSecret123" not in str(exc_info.value)
    assert fake_client.models.calls == 1


def test_analyze_resume_and_job_with_mock_client():
    resume_json = json.dumps(
        {
            "candidate_name": "Rohan Das",
            "email": "rohan@example.com",
            "education": [{"degree": "B.Tech IT", "institution": "XYZ College", "year": "2027"}],
            "technical_skills": ["Python", "SQL"],
            "soft_skills": ["Communication"],
            "projects": [],
            "work_experience": [],
            "certifications": [],
        }
    )
    jd_json = json.dumps(
        {
            "job_title": "Junior Python Developer",
            "is_valid_job_description": True,
            "required_technical_skills": ["Python", "SQL", "Git"],
            "preferred_skills": ["Docker"],
            "job_responsibilities": ["Build backend APIs"],
        }
    )

    resume_result = analyze_resume_with_gemini(
        "Rohan Das B.Tech IT student skilled in Python and SQL.",
        client=_FakeClient(responses=[resume_json]),
    )
    jd_result = analyze_job_description_with_gemini(
        "Hiring Junior Python Developer with Python, SQL, and Git skills to build backend APIs.",
        client=_FakeClient(responses=[jd_json]),
    )

    assert isinstance(resume_result, ResumeAnalysis)
    assert resume_result.candidate_name == "Rohan Das"
    assert isinstance(jd_result, JobDescriptionAnalysis)
    assert jd_result.job_title == "Junior Python Developer"


def test_list_and_select_supported_models():
    models = [
        SimpleNamespace(name="models/gemini-2.5-flash", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/embedding-001", supported_actions=["embedContent"]),
    ]
    fake_client = _FakeClient(models=models)
    available = list_available_models(client=fake_client)
    selected = select_supported_model(preferred_model="gemini-nonexistent", client=fake_client)

    assert available == ["gemini-2.5-flash"]
    assert selected == "gemini-2.5-flash"


def test_generate_recommendations_and_report():
    resume = ResumeAnalysis(
        candidate_name="Sneha Rao",
        email=None,
        technical_skills=["Python", "SQL"],
    )
    job = JobDescriptionAnalysis(
        job_title="Data Analyst",
        required_technical_skills=["Python", "SQL", "Tableau"],
    )
    match_result = calculate_job_match(resume, job)

    rec_json = json.dumps(
        {
            "resume_strengths": ["Solid Python and SQL fundamentals"],
            "weak_sections": ["Missing data visualization tools"],
            "improvement_suggestions": ["Learn Tableau basics and add a dashboard project"],
            "project_description_improvements": ["Quantify dataset size and insights"],
            "skills_to_learn": ["Tableau"],
            "formatting_suggestions": ["Add a concise summary at the top"],
        }
    )
    recs = generate_resume_recommendations(
        resume,
        job,
        match_result,
        client=_FakeClient(responses=[rec_json]),
    )

    assert isinstance(recs, ResumeImprovements)
    assert recs.skills_to_learn == ["Tableau"]

    report_txt = format_analysis_report_txt(resume, job, match_result, recs)
    assert "Sneha Rao" in report_txt
    assert "66.67%" in report_txt
    assert "Tableau" in report_txt


def test_fallback_recommendations_never_fabricate():
    resume = ResumeAnalysis(technical_skills=["Python"])
    job = JobDescriptionAnalysis(
        job_title="Backend Intern",
        required_technical_skills=["Python", "Docker"],
    )
    match_result = calculate_job_match(resume, job)
    fallback = build_fallback_recommendations(resume, job, match_result)

    assert isinstance(fallback, ResumeImprovements)
    assert "Docker" in fallback.skills_to_learn
    assert len(fallback.weak_sections) >= 1

