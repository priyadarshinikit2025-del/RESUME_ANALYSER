"""Unit tests for Stage 4: skill normalization, match scoring, and gap analysis."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.job_matcher import calculate_job_match, deduplicate_skills, normalize_skill
from modules.validator import JobDescriptionAnalysis, ProjectItem, ResumeAnalysis


def test_normalize_skill_aliases():
    assert normalize_skill("Python 3") == "python"
    assert normalize_skill("py") == "python"
    assert normalize_skill("React.js") == "react"
    assert normalize_skill("ReactJS") == "react"
    assert normalize_skill("Postgres") == "postgresql"
    assert normalize_skill("Scikit Learn") == "scikit-learn"
    assert normalize_skill("GenAI") == "generative ai"


def test_deduplicate_skills_preserves_first_occurrence():
    pairs = deduplicate_skills(["Python", "python 3", "SQL", "Structured Query Language", "Git"])
    assert [canon for canon, _ in pairs] == ["python", "sql", "git"]
    assert [disp for _, disp in pairs] == ["Python", "SQL", "Git"]


def test_exact_match_score_formula():
    resume = ResumeAnalysis(
        candidate_name="Kavya Iyer",
        technical_skills=["Python 3", "Postgres", "ReactJS"],
        projects=[
            ProjectItem(
                title="Student Portal",
                description="Built REST dashboards",
                technologies=["Python", "SQL"],
            )
        ],
    )
    job = JobDescriptionAnalysis(
        job_title="Software Engineer",
        required_technical_skills=["Python", "PostgreSQL", "Docker", "Git"],
        preferred_skills=["React", "AWS"],
    )

    result = calculate_job_match(resume, job)

    assert result.total_required_skills == 4
    assert result.matched_required_skills == ["Python", "PostgreSQL"]
    assert result.missing_required_skills == ["Docker", "Git"]
    assert result.match_score == 50.0
    assert result.matched_preferred_skills == ["React"]
    assert result.missing_preferred_skills == ["AWS"]
    assert result.preferred_match_score == 50.0


def test_partial_skill_detection_related_and_context():
    resume = ResumeAnalysis(
        candidate_name="Arjun Mehta",
        technical_skills=["Python", "Flask"],
        projects=[
            ProjectItem(
                title="Analytics App",
                description="Used Docker containers for local testing and built APIs.",
                technologies=["Python", "Flask"],
            )
        ],
    )
    job = JobDescriptionAnalysis(
        job_title="Backend Developer",
        required_technical_skills=["Python", "FastAPI", "Docker", "Kubernetes"],
    )

    result = calculate_job_match(resume, job)

    assert result.matched_required_skills == ["Python"]
    partial_names = [item.required_skill for item in result.partially_supported_skills]
    assert "FastAPI" in partial_names
    assert "Docker" in partial_names
    assert result.missing_required_skills == ["Kubernetes"]
    # Exact formula: 1 / 4 * 100 = 25.0 (partial matches do not inflate strict score)
    assert result.match_score == 25.0


def test_relevant_projects_and_unrelated_resume():
    resume = ResumeAnalysis(
        candidate_name="Test Candidate",
        technical_skills=["Photoshop", "Illustrator"],
        projects=[ProjectItem(title="Poster Design", description="Created brochures", technologies=["Canva"])],
    )
    job = JobDescriptionAnalysis(
        job_title="ML Engineer",
        required_technical_skills=["Python", "PyTorch", "SQL"],
    )

    result = calculate_job_match(resume, job)
    assert result.match_score == 0.0
    assert result.relevant_projects == []
    assert len(result.missing_required_skills) == 3
    assert len(result.improvement_areas) >= 1


def test_zero_required_skills_does_not_crash():
    resume = ResumeAnalysis(technical_skills=["Python"])
    job = JobDescriptionAnalysis(required_technical_skills=[], preferred_skills=["Git"])

    result = calculate_job_match(resume, job)
    assert result.match_score == 0.0
    assert result.total_required_skills == 0
