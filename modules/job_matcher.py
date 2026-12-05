"""Deterministic skill normalization, Python-based match scoring, and gap analysis."""

from dataclasses import dataclass, field
import re

from modules.validator import JobDescriptionAnalysis, ResumeAnalysis

# Canonical alias mapping (all keys and values in lowercase)
SKILL_ALIASES: dict[str, str] = {
    "py": "python",
    "python3": "python",
    "python 3": "python",
    "js": "javascript",
    "ecmascript": "javascript",
    "ts": "typescript",
    "reactjs": "react",
    "react.js": "react",
    "nextjs": "next.js",
    "nodejs": "node.js",
    "node js": "node.js",
    "node": "node.js",
    "expressjs": "express.js",
    "express": "express.js",
    "postgres": "postgresql",
    "psql": "postgresql",
    "mysql db": "mysql",
    "mongo": "mongodb",
    "structured query language": "sql",
    "html5": "html",
    "css3": "css",
    "cpp": "c++",
    "c plus plus": "c++",
    "csharp": "c#",
    "c sharp": "c#",
    "ml": "machine learning",
    "dl": "deep learning",
    "ai": "artificial intelligence",
    "nlp": "natural language processing",
    "genai": "generative ai",
    "gen ai": "generative ai",
    "llm": "large language models",
    "llms": "large language models",
    "scikit learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "tf": "tensorflow",
    "powerbi": "power bi",
    "ms excel": "excel",
    "microsoft excel": "excel",
    "k8s": "kubernetes",
    "amazon web services": "aws",
    "google cloud": "gcp",
    "google cloud platform": "gcp",
    "microsoft azure": "azure",
    "rest": "rest api",
    "rest apis": "rest api",
    "restful api": "rest api",
    "restful apis": "rest api",
    "git version control": "git",
    "github actions": "ci/cd",
    "oop": "object-oriented programming",
    "oops": "object-oriented programming",
    "dsa": "data structures and algorithms",
}

# Related skill groups used to detect partial support when an exact skill is missing
RELATED_SKILL_FAMILIES: dict[str, set[str]] = {
    "Python Web Frameworks": {"fastapi", "flask", "django"},
    "Frontend Frameworks": {"react", "angular", "vue", "next.js"},
    "Relational Databases": {"sql", "mysql", "postgresql", "sqlite", "oracle"},
    "NoSQL Databases": {"mongodb", "redis", "dynamodb", "firebase"},
    "Cloud Platforms": {"aws", "gcp", "azure"},
    "Deep Learning Frameworks": {"pytorch", "tensorflow", "keras"},
    "Data Visualization": {"plotly", "matplotlib", "seaborn", "power bi", "tableau"},
    "Containerization & DevOps": {"docker", "kubernetes", "ci/cd"},
    "JavaScript Runtimes & Backend": {"node.js", "express.js", "typescript", "javascript"},
}


@dataclass
class PartialSkillMatch:
    """Represents a required skill that has indirect or adjacent evidence in the resume."""

    required_skill: str
    reason: str
    related_candidate_skills: list[str] = field(default_factory=list)


@dataclass
class RelevantProject:
    """Represents a candidate project that aligns with job skills or responsibilities."""

    title: str
    description: str | None
    matched_technologies: list[str] = field(default_factory=list)


@dataclass
class JobMatchResult:
    """Complete deterministic job matching and skill-gap analysis output."""

    match_score: float
    total_required_skills: int
    matched_required_skills: list[str]
    missing_required_skills: list[str]
    partially_supported_skills: list[PartialSkillMatch]
    matched_preferred_skills: list[str]
    missing_preferred_skills: list[str]
    preferred_match_score: float
    candidate_skills: list[str]
    extra_candidate_skills: list[str]
    relevant_projects: list[RelevantProject]
    improvement_areas: list[str]


def normalize_skill(skill: str) -> str:
    """Normalize a skill string to a canonical lowercase form for fair comparison."""
    if not skill:
        return ""

    cleaned = skill.strip().lower()
    # Collapse multiple spaces and strip surrounding punctuation (keep +, #, ., / inside names)
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = cleaned.strip(".,;:!?()[]{}\"'")

    # Handle minor separators like "react js" -> "react.js" before alias lookup
    if cleaned in SKILL_ALIASES:
        return SKILL_ALIASES[cleaned]

    no_extra_dots = cleaned.replace(" .", ".").strip()
    return SKILL_ALIASES.get(no_extra_dots, no_extra_dots)


def deduplicate_skills(skills: list[str]) -> list[tuple[str, str]]:
    """Return a list of (canonical_key, display_name) pairs without duplicates."""
    seen: set[str] = set()
    result: list[tuple[str, str]] = []
    for raw in skills:
        canonical = normalize_skill(raw)
        if not canonical or canonical in seen:
            continue
        seen.add(canonical)
        result.append((canonical, raw.strip()))
    return result


def _collect_candidate_skills(resume: ResumeAnalysis) -> list[tuple[str, str]]:
    """Combine explicit technical skills and project technologies without duplicates."""
    combined = list(resume.technical_skills)
    for project in resume.projects:
        combined.extend(project.technologies)
    return deduplicate_skills(combined)


def _build_resume_context_text(resume: ResumeAnalysis) -> str:
    """Build searchable lowercase text from project descriptions, experience, and certs."""
    chunks: list[str] = []
    for project in resume.projects:
        chunks.append(project.title)
        if project.description:
            chunks.append(project.description)
    for exp in resume.work_experience:
        chunks.append(exp.role)
        chunks.extend(exp.highlights)
    chunks.extend(resume.certifications)
    for edu in resume.education:
        chunks.append(edu.degree)
    return " ".join(chunks).lower()


def _find_partial_support(
    canonical_req: str,
    display_req: str,
    candidate_skill_map: dict[str, str],
    context_text: str,
) -> PartialSkillMatch | None:
    """Check whether an unmatched required skill has indirect evidence or related skills."""
    related_matches: list[str] = []
    matched_family_name: str | None = None

    for family_name, members in RELATED_SKILL_FAMILIES.items():
        if canonical_req in members:
            for member in members:
                if member != canonical_req and member in candidate_skill_map:
                    related_matches.append(candidate_skill_map[member])
            if related_matches:
                matched_family_name = family_name
                break

    # Check whether the skill name itself appears in project/experience descriptions
    escaped = re.escape(canonical_req)
    mentioned_in_context = bool(re.search(rf"(?<!\w){escaped}(?!\w)", context_text))

    if related_matches and mentioned_in_context:
        return PartialSkillMatch(
            required_skill=display_req,
            reason=(
                f"Mentioned in resume text and supported by related {matched_family_name} "
                f"skill(s): {', '.join(related_matches)}."
            ),
            related_candidate_skills=related_matches,
        )

    if related_matches:
        return PartialSkillMatch(
            required_skill=display_req,
            reason=(
                f"Related {matched_family_name} experience found: "
                f"{', '.join(related_matches)}."
            ),
            related_candidate_skills=related_matches,
        )

    if mentioned_in_context:
        return PartialSkillMatch(
            required_skill=display_req,
            reason="Mentioned in project, experience, or certification text, but not listed as a core skill.",
            related_candidate_skills=[],
        )

    return None


def _find_relevant_projects(
    resume: ResumeAnalysis,
    target_skill_keys: set[str],
) -> list[RelevantProject]:
    """Identify candidate projects whose technologies or text match job skills."""
    relevant: list[RelevantProject] = []
    for project in resume.projects:
        matched_techs: list[str] = []
        seen_techs: set[str] = set()

        for tech in project.technologies:
            canon = normalize_skill(tech)
            if canon in target_skill_keys and canon not in seen_techs:
                seen_techs.add(canon)
                matched_techs.append(tech)

        # Also check project title and description for job skill keywords
        searchable = f"{project.title} {project.description or ''}".lower()
        for skill_key in target_skill_keys:
            if skill_key in seen_techs:
                continue
            if re.search(rf"(?<!\w){re.escape(skill_key)}(?!\w)", searchable):
                seen_techs.add(skill_key)
                matched_techs.append(skill_key)

        if matched_techs:
            relevant.append(
                RelevantProject(
                    title=project.title,
                    description=project.description,
                    matched_technologies=matched_techs,
                )
            )
    return relevant


def _build_improvement_areas(
    resume: ResumeAnalysis,
    missing_required: list[str],
    partially_supported: list[PartialSkillMatch],
    relevant_projects: list[RelevantProject],
    match_score: float,
) -> list[str]:
    """Generate clear, factual gap-analysis bullets without fabricating information."""
    areas: list[str] = []

    if missing_required:
        areas.append(
            f"Learn or highlight missing required skills: {', '.join(missing_required)}."
        )
    if partially_supported:
        partial_names = [item.required_skill for item in partially_supported]
        areas.append(
            f"Strengthen partially supported skills with hands-on practice: {', '.join(partial_names)}."
        )
    if not resume.projects:
        areas.append("Add academic or personal technical projects to demonstrate practical skills.")
    elif not relevant_projects:
        areas.append(
            "Highlight project technologies that directly align with the target job requirements."
        )
    if not resume.work_experience:
        areas.append(
            "Consider adding internships, open-source contributions, or relevant coursework experience."
        )
    if match_score >= 80 and not missing_required:
        areas.append(
            "Strong required-skill alignment; focus on quantifying impact in your project descriptions."
        )

    return areas


def calculate_job_match(
    resume: ResumeAnalysis,
    job: JobDescriptionAnalysis,
) -> JobMatchResult:
    """Compare resume skills against job requirements and compute the exact match score.

    Formula:
        Match Score = (Matched Required Skills / Total Required Skills) * 100
    """
    candidate_pairs = _collect_candidate_skills(resume)
    candidate_map = dict(candidate_pairs)
    candidate_display = [display for _, display in candidate_pairs]

    required_pairs = deduplicate_skills(job.required_technical_skills)
    preferred_pairs = deduplicate_skills(job.preferred_skills)

    # Remove from preferred any skill already listed as required so counts stay clean
    required_keys = {key for key, _ in required_pairs}
    preferred_pairs = [(k, d) for k, d in preferred_pairs if k not in required_keys]

    context_text = _build_resume_context_text(resume)

    matched_required: list[str] = []
    missing_required: list[str] = []
    partially_supported: list[PartialSkillMatch] = []

    for canon_req, display_req in required_pairs:
        if canon_req in candidate_map:
            matched_required.append(display_req)
        else:
            partial = _find_partial_support(
                canonical_req=canon_req,
                display_req=display_req,
                candidate_skill_map=candidate_map,
                context_text=context_text,
            )
            if partial is not None:
                partially_supported.append(partial)
            else:
                missing_required.append(display_req)

    matched_preferred: list[str] = []
    missing_preferred: list[str] = []
    for canon_pref, display_pref in preferred_pairs:
        if canon_pref in candidate_map:
            matched_preferred.append(display_pref)
        else:
            missing_preferred.append(display_pref)

    total_required = len(required_pairs)
    if total_required > 0:
        match_score = round((len(matched_required) / total_required) * 100, 2)
    else:
        match_score = 0.0

    total_preferred = len(preferred_pairs)
    if total_preferred > 0:
        preferred_match_score = round((len(matched_preferred) / total_preferred) * 100, 2)
    else:
        preferred_match_score = 0.0

    all_job_keys = required_keys | {k for k, _ in preferred_pairs}
    extra_candidate_skills = [
        display for canon, display in candidate_pairs if canon not in all_job_keys
    ]

    relevant_projects = _find_relevant_projects(resume, all_job_keys)
    improvement_areas = _build_improvement_areas(
        resume=resume,
        missing_required=missing_required,
        partially_supported=partially_supported,
        relevant_projects=relevant_projects,
        match_score=match_score,
    )

    return JobMatchResult(
        match_score=match_score,
        total_required_skills=total_required,
        matched_required_skills=matched_required,
        missing_required_skills=missing_required,
        partially_supported_skills=partially_supported,
        matched_preferred_skills=matched_preferred,
        missing_preferred_skills=missing_preferred,
        preferred_match_score=preferred_match_score,
        candidate_skills=candidate_display,
        extra_candidate_skills=extra_candidate_skills,
        relevant_projects=relevant_projects,
        improvement_areas=improvement_areas,
    )
