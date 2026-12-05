"""AI-powered resume improvement suggestions and downloadable report formatting."""

import json
from typing import Any, Optional

from modules.gemini_analyzer import generate_structured_json, load_prompt_template
from modules.job_matcher import JobMatchResult
from modules.validator import (
    JobDescriptionAnalysis,
    ResumeAnalysis,
    ResumeImprovements,
    validate_improvement_response,
)


def build_recommendation_context(
    resume: ResumeAnalysis,
    job: JobDescriptionAnalysis,
    match_result: JobMatchResult,
) -> str:
    """Create a grounded JSON summary of verified resume, job, and match data."""
    payload = {
        "candidate_name": resume.candidate_name,
        "education": [edu.model_dump() for edu in resume.education],
        "technical_skills": resume.technical_skills,
        "soft_skills": resume.soft_skills,
        "projects": [proj.model_dump() for proj in resume.projects],
        "work_experience_count": len(resume.work_experience),
        "certifications": resume.certifications,
        "target_job_title": job.job_title,
        "job_responsibilities": job.job_responsibilities,
        "python_match_score_percent": match_result.match_score,
        "matched_required_skills": match_result.matched_required_skills,
        "missing_required_skills": match_result.missing_required_skills,
        "partially_supported_skills": [
            {
                "skill": item.required_skill,
                "reason": item.reason,
            }
            for item in match_result.partially_supported_skills
        ],
        "missing_preferred_skills": match_result.missing_preferred_skills,
    }
    return json.dumps(payload, indent=2)


def generate_resume_recommendations(
    resume: ResumeAnalysis,
    job: JobDescriptionAnalysis,
    match_result: JobMatchResult,
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
    client: Any = None,
) -> ResumeImprovements:
    """Generate structured resume improvement suggestions using Gemini API."""
    template = load_prompt_template("improvement_prompt.txt", version="STRUCTURED_JSON")
    context_json = build_recommendation_context(resume, job, match_result)
    prompt = template.replace("{analysis_context}", context_json)

    raw_response = generate_structured_json(
        prompt_text=prompt,
        model_name=model_name,
        api_key=api_key,
        client=client,
    )
    return validate_improvement_response(raw_response)


def build_fallback_recommendations(
    resume: ResumeAnalysis,
    job: JobDescriptionAnalysis,
    match_result: JobMatchResult,
) -> ResumeImprovements:
    """Create honest, rule-based recommendations if AI recommendation generation fails."""
    strengths: list[str] = []
    weak_sections: list[str] = []
    suggestions: list[str] = []
    project_tips: list[str] = []
    skills_to_learn = list(match_result.missing_required_skills)
    formatting_tips: list[str] = [
        "Use clear section headings (Education, Skills, Projects, Experience, Certifications).",
        "Keep bullet points concise and start each point with an action verb.",
    ]

    if match_result.matched_required_skills:
        strengths.append(
            f"Matches {len(match_result.matched_required_skills)} of {match_result.total_required_skills} "
            f"required skills: {', '.join(match_result.matched_required_skills)}."
        )
    if resume.projects:
        strengths.append(f"Includes {len(resume.projects)} technical project(s) demonstrating hands-on work.")
    if resume.education:
        strengths.append("Education details are clearly included.")

    if not resume.projects:
        weak_sections.append("Projects section is missing or empty.")
        project_tips.append("Add 1-2 academic or personal projects that use the target job's tech stack.")
    else:
        project_tips.append(
            "Ensure each project clearly states the problem solved, tools used, and measurable outcome."
        )

    if not resume.work_experience:
        weak_sections.append("Work Experience / Internships section has no entries.")
    if match_result.missing_required_skills:
        weak_sections.append(
            f"Missing required technical skills: {', '.join(match_result.missing_required_skills)}."
        )
        suggestions.append(
            "Build a small portfolio project or complete coursework covering the missing required skills."
        )

    if match_result.partially_supported_skills:
        partial_names = [p.required_skill for p in match_result.partially_supported_skills]
        suggestions.append(
            f"Move verified partial skills into your main Skills section if you are comfortable using them: {', '.join(partial_names)}."
        )

    for skill in match_result.missing_preferred_skills:
        if skill not in skills_to_learn:
            skills_to_learn.append(skill)

    if not strengths:
        strengths.append("Resume structure was parsed successfully and is ready for targeted improvements.")
    if not suggestions:
        suggestions.append("Tailor your resume summary and project keywords closely to the target job description.")

    return ResumeImprovements(
        resume_strengths=strengths,
        weak_sections=weak_sections,
        improvement_suggestions=suggestions,
        project_description_improvements=project_tips,
        skills_to_learn=skills_to_learn,
        formatting_suggestions=formatting_tips,
    )


def format_analysis_report_txt(
    resume: ResumeAnalysis,
    job: JobDescriptionAnalysis,
    match_result: JobMatchResult,
    improvements: Optional[ResumeImprovements] = None,
) -> str:
    """Format the full resume analysis, job match, and recommendations as downloadable TXT."""
    lines: list[str] = [
        "============================================================",
        "          AI RESUME ANALYZER & JOB MATCHER REPORT",
        "============================================================",
        "",
        f"Candidate Name : {resume.candidate_name or 'Not mentioned'}",
        f"Email          : {resume.email or 'Not mentioned'}",
        f"Target Role    : {job.job_title or 'Not specified'}",
        f"Match Score    : {match_result.match_score:.2f}% "
        f"({len(match_result.matched_required_skills)}/{match_result.total_required_skills} required skills)",
        "",
        "--- EDUCATION ---",
    ]

    if resume.education:
        for edu in resume.education:
            details = " | ".join(p for p in [edu.degree, edu.institution, edu.year] if p)
            lines.append(f"- {details}")
    else:
        lines.append("- None mentioned")

    lines.extend([
        "",
        "--- SKILL GAP ANALYSIS ---",
        f"Matched Required Skills  : {', '.join(match_result.matched_required_skills) or 'None'}",
        f"Missing Required Skills  : {', '.join(match_result.missing_required_skills) or 'None'}",
        f"Matched Preferred Skills : {', '.join(match_result.matched_preferred_skills) or 'None'}",
        f"Missing Preferred Skills : {', '.join(match_result.missing_preferred_skills) or 'None'}",
    ])

    if match_result.partially_supported_skills:
        lines.append("Partially Supported Skills:")
        for partial in match_result.partially_supported_skills:
            lines.append(f"  * {partial.required_skill}: {partial.reason}")

    lines.extend(["", "--- RELEVANT PROJECTS ---"])
    if match_result.relevant_projects:
        for proj in match_result.relevant_projects:
            techs = ", ".join(proj.matched_technologies)
            lines.append(f"- {proj.title} (Matched: {techs})")
            if proj.description:
                lines.append(f"  {proj.description}")
    else:
        lines.append("- No directly matching projects identified")

    if improvements:
        sections = [
            ("RESUME STRENGTHS", improvements.resume_strengths),
            ("WEAK SECTIONS", improvements.weak_sections),
            ("IMPROVEMENT SUGGESTIONS", improvements.improvement_suggestions),
            ("PROJECT DESCRIPTION IMPROVEMENTS", improvements.project_description_improvements),
            ("RELEVANT SKILLS TO LEARN", improvements.skills_to_learn),
            ("FORMATTING SUGGESTIONS", improvements.formatting_suggestions),
        ]
        for title, items in sections:
            lines.extend(["", f"--- {title} ---"])
            if items:
                for item in items:
                    lines.append(f"- {item}")
            else:
                lines.append("- None")

    lines.append("")
    return "\n".join(lines)
