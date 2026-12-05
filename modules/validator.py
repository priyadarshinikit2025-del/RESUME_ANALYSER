"""Input validation and Pydantic schema validation for Gemini JSON responses."""

import json
import re
from typing import Any, Optional, TypeVar

from pydantic import BaseModel, Field, ValidationError, field_validator

import config

T = TypeVar("T", bound=BaseModel)


class InputValidationError(Exception):
    """Friendly exception raised when user input or AI output fails validation."""


def _clean_optional_str(value: Any) -> Optional[str]:
    """Normalize blank or placeholder strings to None."""
    if value is None:
        return None
    text = str(value).strip()
    if text.lower() in {"", "null", "none", "n/a", "na", "not mentioned", "unknown"}:
        return None
    return text


def _clean_str_list(values: Any) -> list[str]:
    """Clean, strip, and deduplicate a list of strings while preserving order."""
    if values is None:
        return []
    if not isinstance(values, list):
        raise ValueError("Expected a list of strings.")

    cleaned: list[str] = []
    seen_lower: set[str] = set()
    for item in values:
        if item is None:
            continue
        text = str(item).strip()
        if not text or text.lower() in {"null", "none", "n/a"}:
            continue
        lower = text.lower()
        if lower not in seen_lower:
            seen_lower.add(lower)
            cleaned.append(text)
    return cleaned


class EducationItem(BaseModel):
    """Structured education entry extracted from a resume."""

    degree: str
    institution: Optional[str] = None
    year: Optional[str] = None

    @field_validator("degree", mode="before")
    @classmethod
    def validate_degree(cls, value: Any) -> str:
        text = _clean_optional_str(value)
        if not text:
            raise ValueError("Education degree cannot be empty.")
        return text

    @field_validator("institution", "year", mode="before")
    @classmethod
    def validate_optional_fields(cls, value: Any) -> Optional[str]:
        return _clean_optional_str(value)


class ProjectItem(BaseModel):
    """Structured project entry extracted from a resume."""

    title: str
    description: Optional[str] = None
    technologies: list[str] = Field(default_factory=list)

    @field_validator("title", mode="before")
    @classmethod
    def validate_title(cls, value: Any) -> str:
        text = _clean_optional_str(value)
        if not text:
            raise ValueError("Project title cannot be empty.")
        return text

    @field_validator("description", mode="before")
    @classmethod
    def validate_description(cls, value: Any) -> Optional[str]:
        return _clean_optional_str(value)

    @field_validator("technologies", mode="before")
    @classmethod
    def validate_technologies(cls, value: Any) -> list[str]:
        return _clean_str_list(value)


class WorkExperienceItem(BaseModel):
    """Structured work or internship experience entry extracted from a resume."""

    role: str
    company: Optional[str] = None
    duration: Optional[str] = None
    highlights: list[str] = Field(default_factory=list)

    @field_validator("role", mode="before")
    @classmethod
    def validate_role(cls, value: Any) -> str:
        text = _clean_optional_str(value)
        if not text:
            raise ValueError("Work experience role cannot be empty.")
        return text

    @field_validator("company", "duration", mode="before")
    @classmethod
    def validate_optional_fields(cls, value: Any) -> Optional[str]:
        return _clean_optional_str(value)

    @field_validator("highlights", mode="before")
    @classmethod
    def validate_highlights(cls, value: Any) -> list[str]:
        return _clean_str_list(value)


class ResumeAnalysis(BaseModel):
    """Validated JSON schema for Gemini resume extraction."""

    candidate_name: Optional[str] = None
    email: Optional[str] = None
    education: list[EducationItem] = Field(default_factory=list)
    technical_skills: list[str] = Field(default_factory=list)
    soft_skills: list[str] = Field(default_factory=list)
    projects: list[ProjectItem] = Field(default_factory=list)
    work_experience: list[WorkExperienceItem] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)

    @field_validator("candidate_name", "email", mode="before")
    @classmethod
    def validate_scalars(cls, value: Any) -> Optional[str]:
        return _clean_optional_str(value)

    @field_validator("technical_skills", "soft_skills", "certifications", mode="before")
    @classmethod
    def validate_skill_lists(cls, value: Any) -> list[str]:
        return _clean_str_list(value)

    @field_validator("education", mode="before")
    @classmethod
    def coerce_education(cls, value: Any) -> list[Any]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("education must be a list.")
        normalized = []
        for item in value:
            if isinstance(item, str) and item.strip():
                normalized.append({"degree": item.strip()})
            elif isinstance(item, (dict, BaseModel)):
                normalized.append(item)
        return normalized

    @field_validator("projects", mode="before")
    @classmethod
    def coerce_projects(cls, value: Any) -> list[Any]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("projects must be a list.")
        normalized = []
        for item in value:
            if isinstance(item, str) and item.strip():
                normalized.append({"title": item.strip()})
            elif isinstance(item, (dict, BaseModel)):
                normalized.append(item)
        return normalized

    @field_validator("work_experience", mode="before")
    @classmethod
    def coerce_experience(cls, value: Any) -> list[Any]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("work_experience must be a list.")
        normalized = []
        for item in value:
            if isinstance(item, str) and item.strip():
                normalized.append({"role": item.strip()})
            elif isinstance(item, (dict, BaseModel)):
                normalized.append(item)
        return normalized


class JobDescriptionAnalysis(BaseModel):
    """Validated JSON schema for Gemini job description extraction."""

    job_title: Optional[str] = None
    is_valid_job_description: bool = True
    required_technical_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    job_responsibilities: list[str] = Field(default_factory=list)

    @field_validator("job_title", mode="before")
    @classmethod
    def validate_job_title(cls, value: Any) -> Optional[str]:
        return _clean_optional_str(value)

    @field_validator(
        "required_technical_skills",
        "preferred_skills",
        "job_responsibilities",
        mode="before",
    )
    @classmethod
    def validate_lists(cls, value: Any) -> list[str]:
        return _clean_str_list(value)


class ResumeImprovements(BaseModel):
    """Validated JSON schema for AI resume improvement recommendations."""

    resume_strengths: list[str] = Field(default_factory=list)
    weak_sections: list[str] = Field(default_factory=list)
    improvement_suggestions: list[str] = Field(default_factory=list)
    project_description_improvements: list[str] = Field(default_factory=list)
    skills_to_learn: list[str] = Field(default_factory=list)
    formatting_suggestions: list[str] = Field(default_factory=list)

    @field_validator(
        "resume_strengths",
        "weak_sections",
        "improvement_suggestions",
        "project_description_improvements",
        "skills_to_learn",
        "formatting_suggestions",
        mode="before",
    )
    @classmethod
    def validate_all_lists(cls, value: Any) -> list[str]:
        return _clean_str_list(value)


def validate_resume_text_input(resume_text: str) -> str:
    """Validate extracted resume text before sending it to Gemini."""
    if not resume_text or not resume_text.strip():
        raise InputValidationError("Resume text is empty. Please upload a valid resume.")

    cleaned = resume_text.strip()
    if len(cleaned) < config.MIN_RESUME_CHARS:
        raise InputValidationError(
            "Resume text is too short to analyze. Please upload a complete resume."
        )

    return cleaned[: config.MAX_TEXT_CHARS_FOR_AI]


def validate_job_description_input(job_description: str) -> str:
    """Validate user-provided job description text for emptiness or gibberish."""
    if not job_description or not job_description.strip():
        raise InputValidationError("Please enter a job description before analyzing.")

    cleaned = job_description.strip()
    if len(cleaned) < config.MIN_JOB_DESC_CHARS:
        raise InputValidationError(
            f"Job description is too short (minimum {config.MIN_JOB_DESC_CHARS} characters). "
            "Please paste a realistic job description."
        )

    words = re.findall(r"[A-Za-z]{2,}", cleaned)
    if len(words) < 4:
        raise InputValidationError(
            "The job description does not appear to contain meaningful job requirements."
        )

    return cleaned[: config.MAX_TEXT_CHARS_FOR_AI]


def strip_markdown_json_fences(raw_text: str) -> str:
    """Remove ```json ... ``` code fences if present around a JSON string."""
    if not raw_text:
        return ""
    stripped = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return stripped


def parse_and_validate_json(raw_response: str, model_cls: type[T]) -> T:
    """Parse raw JSON text and validate it against a Pydantic model."""
    if not raw_response or not raw_response.strip():
        raise InputValidationError("Gemini returned an empty response. Please try again.")

    json_text = strip_markdown_json_fences(raw_response)
    try:
        parsed_data = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise InputValidationError(
            "Gemini returned a response that was not valid JSON. Please try again."
        ) from exc

    if not isinstance(parsed_data, dict):
        raise InputValidationError("Expected a JSON object from Gemini response.")

    try:
        return model_cls.model_validate(parsed_data)
    except ValidationError as exc:
        raise InputValidationError(
            "The AI response did not match the expected structure. Please retry."
        ) from exc


def validate_resume_response(raw_response: str) -> ResumeAnalysis:
    """Parse and validate Gemini's resume extraction JSON."""
    return parse_and_validate_json(raw_response, ResumeAnalysis)


def validate_job_response(raw_response: str) -> JobDescriptionAnalysis:
    """Parse and validate Gemini's job description JSON."""
    job_data = parse_and_validate_json(raw_response, JobDescriptionAnalysis)
    if not job_data.is_valid_job_description:
        raise InputValidationError(
            "The entered text does not look like a valid job description. "
            "Please paste a real role description with skills and responsibilities."
        )
    if (
        not job_data.required_technical_skills
        and not job_data.preferred_skills
        and not job_data.job_responsibilities
    ):
        raise InputValidationError(
            "No skills or responsibilities could be found in the job description. "
            "Please provide a more detailed job description."
        )
    return job_data


def validate_improvement_response(raw_response: str) -> ResumeImprovements:
    """Parse and validate Gemini's improvement recommendations JSON."""
    return parse_and_validate_json(raw_response, ResumeImprovements)
