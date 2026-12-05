"""Streamlit web application for the AI Resume Analyzer and Job Matcher."""

from typing import Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from modules.evaluation import EvaluationSummary, run_evaluation_suite
from modules.gemini_analyzer import (
    GeminiServiceError,
    analyze_job_description_with_gemini,
    analyze_resume_with_gemini,
    list_available_models,
    load_prompt_template,
)
from modules.job_matcher import JobMatchResult, calculate_job_match
from modules.recommendations import (
    build_fallback_recommendations,
    format_analysis_report_txt,
    generate_resume_recommendations,
)
from modules.resume_parser import ParsedResume, ResumeParsingError, parse_uploaded_file
from modules.validator import (
    InputValidationError,
    JobDescriptionAnalysis,
    ResumeAnalysis,
    ResumeImprovements,
)

st.set_page_config(
    page_title="AI Resume Analyzer & Job Matcher",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


def init_session_state() -> None:
    """Initialize all Streamlit session state keys safely."""
    defaults = {
        "parsed_resume": None,
        "resume_analysis": None,
        "job_description_text": "",
        "job_analysis": None,
        "match_result": None,
        "improvements": None,
        "available_models": [],
        "selected_model": config.GEMINI_MODEL,
        "prompt_version": "STRUCTURED_JSON",
        "uploader_key": 0,
        "eval_summary": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_session_state() -> None:
    """Clear current resume, job description, and analysis results."""
    st.session_state["parsed_resume"] = None
    st.session_state["resume_analysis"] = None
    st.session_state["job_description_text"] = ""
    st.session_state["job_analysis"] = None
    st.session_state["match_result"] = None
    st.session_state["improvements"] = None
    st.session_state["uploader_key"] += 1


def inject_custom_css() -> None:
    """Apply a clean blue-and-white theme with responsive cards and badges."""
    st.markdown(
        """
        <style>
            .hero-banner {
                background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
                color: #FFFFFF;
                padding: 1.75rem 2rem;
                border-radius: 14px;
                margin-bottom: 1.5rem;
                box-shadow: 0 6px 18px rgba(37, 99, 235, 0.16);
            }
            .hero-banner h1 {
                margin: 0 0 0.4rem 0;
                font-size: 2rem;
                color: #FFFFFF;
            }
            .hero-banner p {
                margin: 0;
                font-size: 1.02rem;
                color: #DBEAFE;
            }
            .info-card {
                background-color: #F8FAFC;
                border: 1px solid #DBEAFE;
                border-left: 4px solid #2563EB;
                border-radius: 10px;
                padding: 1rem 1.2rem;
                margin-bottom: 1rem;
            }
            .info-card h4 {
                margin: 0 0 0.4rem 0;
                color: #1E3A8A;
            }
            .skill-chip {
                display: inline-block;
                padding: 0.25rem 0.65rem;
                margin: 0.2rem 0.25rem 0.2rem 0;
                border-radius: 999px;
                font-size: 0.85rem;
                font-weight: 500;
            }
            .chip-match {
                background-color: #DCFCE7;
                color: #166534;
                border: 1px solid #86EFAC;
            }
            .chip-missing {
                background-color: #FEE2E2;
                color: #991B1B;
                border: 1px solid #FCA5A5;
            }
            .chip-partial {
                background-color: #FEF3C7;
                color: #92400E;
                border: 1px solid #FDE68A;
            }
            .chip-neutral {
                background-color: #EFF6FF;
                color: #1E40AF;
                border: 1px solid #BFDBFE;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_skill_chips(skills: list[str], css_class: str, empty_message: str) -> None:
    """Render skills as neat pill badges."""
    if not skills:
        st.caption(empty_message)
        return
    chips_html = "".join(
        f'<span class="skill-chip {css_class}">{skill}</span>' for skill in skills
    )
    st.markdown(chips_html, unsafe_allow_html=True)


def build_match_score_chart(match_score: float) -> go.Figure:
    """Create a Plotly gauge chart for the overall match percentage."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=match_score,
            number={"suffix": "%", "font": {"size": 36, "color": "#1E3A8A"}},
            title={"text": "Required Skill Match Score", "font": {"size": 16, "color": "#1E293B"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748B"},
                "bar": {"color": "#2563EB"},
                "bgcolor": "#FFFFFF",
                "borderwidth": 1,
                "bordercolor": "#CBD5E1",
                "steps": [
                    {"range": [0, 40], "color": "#FEE2E2"},
                    {"range": [40, 75], "color": "#FEF3C7"},
                    {"range": [75, 100], "color": "#DCFCE7"},
                ],
            },
        )
    )
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=20), paper_bgcolor="white")
    return fig


def build_skill_comparison_chart(match_result: JobMatchResult) -> go.Figure:
    """Create a Plotly bar chart comparing matched, partial, and missing skills."""
    categories = [
        "Matched Required",
        "Partially Supported",
        "Missing Required",
        "Matched Preferred",
        "Missing Preferred",
    ]
    counts = [
        len(match_result.matched_required_skills),
        len(match_result.partially_supported_skills),
        len(match_result.missing_required_skills),
        len(match_result.matched_preferred_skills),
        len(match_result.missing_preferred_skills),
    ]
    colors = ["#16A34A", "#F59E0B", "#DC2626", "#2563EB", "#94A3B8"]

    fig = go.Figure(
        data=[
            go.Bar(
                x=categories,
                y=counts,
                marker_color=colors,
                text=counts,
                textposition="auto",
            )
        ]
    )
    fig.update_layout(
        title="Skill Comparison Breakdown",
        xaxis_title="Category",
        yaxis_title="Number of Skills",
        yaxis=dict(dtick=1),
        height=280,
        margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor="white",
        plot_bgcolor="#F8FAFC",
    )
    return fig


def handle_resume_upload_widget(widget_key_suffix: str) -> Optional[ParsedResume]:
    """Render file uploader, validate/parse in-memory, and show optional text preview."""
    uploaded_file = st.file_uploader(
        "Upload Resume (PDF or DOCX, max 5 MB)",
        type=["pdf", "docx"],
        key=f"resume_uploader_{widget_key_suffix}_{st.session_state['uploader_key']}",
        help="Your file is processed in memory and is never saved permanently.",
    )

    if uploaded_file is not None:
        try:
            parsed = parse_uploaded_file(uploaded_file)
            st.session_state["parsed_resume"] = parsed
        except ResumeParsingError as exc:
            st.error(str(exc))
            return None

    parsed_resume: Optional[ParsedResume] = st.session_state.get("parsed_resume")
    if parsed_resume is not None:
        st.success(
            f"Loaded **{parsed_resume.filename}** "
            f"({parsed_resume.file_type.upper()}, {parsed_resume.char_count} characters)"
        )
        with st.expander("Preview Extracted Resume Text"):
            st.text_area(
                "Extracted Text",
                value=parsed_resume.text,
                height=220,
                disabled=True,
                label_visibility="collapsed",
            )
    return parsed_resume


def render_resume_profile(resume: ResumeAnalysis) -> None:
    """Display structured resume data clearly."""
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f"""
            <div class="info-card">
                <h4>Candidate Overview</h4>
                <p><strong>Name:</strong> {resume.candidate_name or 'Not mentioned'}</p>
                <p><strong>Email:</strong> {resume.email or 'Not mentioned'}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        edu_lines = [
            " — ".join(p for p in [e.degree, e.institution, e.year] if p)
            for e in resume.education
        ]
        edu_html = "<br>".join(f"• {line}" for line in edu_lines) if edu_lines else "Not mentioned"
        st.markdown(
            f"""
            <div class="info-card">
                <h4>Education</h4>
                <p>{edu_html}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Technical & Soft Skills")
    skill_col1, skill_col2 = st.columns(2)
    with skill_col1:
        st.markdown("**Technical Skills**")
        render_skill_chips(resume.technical_skills, "chip-neutral", "No technical skills extracted.")
    with skill_col2:
        st.markdown("**Soft Skills**")
        render_skill_chips(resume.soft_skills, "chip-neutral", "No soft skills extracted.")

    proj_col, exp_col = st.columns(2)
    with proj_col:
        st.subheader("Projects")
        if resume.projects:
            for proj in resume.projects:
                with st.container(border=True):
                    st.markdown(f"**{proj.title}**")
                    if proj.description:
                        st.write(proj.description)
                    if proj.technologies:
                        st.caption("Tech: " + ", ".join(proj.technologies))
        else:
            st.info("No projects mentioned in the resume.")

    with exp_col:
        st.subheader("Work Experience & Certifications")
        if resume.work_experience:
            for exp in resume.work_experience:
                with st.container(border=True):
                    header = " — ".join(p for p in [exp.role, exp.company, exp.duration] if p)
                    st.markdown(f"**{header}**")
                    for h in exp.highlights:
                        st.write(f"• {h}")
        else:
            st.info("No work experience mentioned in the resume.")

        if resume.certifications:
            st.markdown("**Certifications**")
            for cert in resume.certifications:
                st.write(f"• {cert}")


def render_recommendation_cards(improvements: ResumeImprovements) -> None:
    """Display AI recommendations in clean two-column cards."""
    cards = [
        ("Resume Strengths", improvements.resume_strengths),
        ("Weak Sections", improvements.weak_sections),
        ("Improvement Suggestions", improvements.improvement_suggestions),
        ("Project Description Tips", improvements.project_description_improvements),
        ("Skills to Learn", improvements.skills_to_learn),
        ("Formatting Suggestions", improvements.formatting_suggestions),
    ]

    for idx in range(0, len(cards), 2):
        col_left, col_right = st.columns(2)
        for col, (title, items) in zip((col_left, col_right), cards[idx : idx + 2]):
            with col:
                with st.container(border=True):
                    st.markdown(f"#### {title}")
                    if items:
                        for item in items:
                            st.write(f"• {item}")
                    else:
                        st.caption("No issues identified in this section.")


def render_home_page() -> None:
    """Render the main dashboard overview page."""
    st.markdown(
        """
        <div class="hero-banner">
            <h1>AI Resume Analyzer & Job Matcher</h1>
            <p>Upload your resume, compare it against any job description, inspect transparent skill-gap scores, and receive grounded AI improvement tips.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Supported Formats", "PDF & DOCX", "Up to 5 MB")
    m2.metric("Active AI Model", st.session_state["selected_model"], "Configurable")
    m3.metric(
        "Gemini API Key",
        "Configured" if config.is_api_key_configured() else "Missing (.env)",
        "Secure env var",
    )

    st.markdown("### How It Works")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            '<div class="info-card"><h4>1. Upload Resume</h4><p>Extract text cleanly from PDF or DOCX files in memory.</p></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="info-card"><h4>2. AI Extraction</h4><p>Gemini extracts structured JSON skills, projects, and education without inventing facts.</p></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="info-card"><h4>3. Python Scoring</h4><p>Deterministic Python logic normalizes synonyms and computes the exact match %.</p></div>',
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            '<div class="info-card"><h4>4. Action Plan</h4><p>Get targeted resume improvements and download a full TXT report.</p></div>',
            unsafe_allow_html=True,
        )

    if st.session_state.get("match_result") is not None:
        st.success(
            f"Latest Match Score on file: **{st.session_state['match_result'].match_score:.2f}%** — "
            "open **Job Matching** in the sidebar to review or download your report."
        )


def render_resume_analysis_page() -> None:
    """Render standalone Resume Upload & AI Extraction page."""
    st.header("Resume Analysis")
    st.write("Upload your PDF or DOCX resume to extract structured candidate information using Gemini.")

    parsed = handle_resume_upload_widget("resume_page")

    col_btn, col_reset = st.columns([2, 1])
    with col_btn:
        analyze_clicked = st.button("Extract Resume Details", type="primary", width="stretch")
    with col_reset:
        if st.button("Reset Session", width="stretch", key="reset_resume_page"):
            reset_session_state()
            st.rerun()

    if analyze_clicked:
        if parsed is None:
            st.warning("Please upload a valid PDF or DOCX resume first.")
        else:
            with st.spinner("Analyzing resume with Gemini..."):
                try:
                    analysis = analyze_resume_with_gemini(
                        parsed.text,
                        model_name=st.session_state["selected_model"],
                        prompt_version=st.session_state["prompt_version"],
                    )
                    st.session_state["resume_analysis"] = analysis
                    st.success("Resume analyzed and validated successfully!")
                except (GeminiServiceError, InputValidationError) as exc:
                    st.error(str(exc))

    if st.session_state.get("resume_analysis") is not None:
        st.divider()
        render_resume_profile(st.session_state["resume_analysis"])


def render_job_matching_page() -> None:
    """Render the end-to-end Resume + Job Description Matcher & Results Dashboard."""
    st.header("Job Matching & Gap Analysis")
    st.write("Upload your resume, paste a target job description, and calculate your exact match score.")

    left_col, right_col = st.columns(2)
    with left_col:
        st.subheader("Step 1: Resume")
        parsed = handle_resume_upload_widget("matcher_page")
    with right_col:
        st.subheader("Step 2: Job Description")
        jd_input = st.text_area(
            "Paste the target job description here",
            value=st.session_state.get("job_description_text", ""),
            height=210,
            placeholder="Example: Looking for a Python Developer skilled in Python, SQL, FastAPI, Git, and Docker...",
        )
        st.session_state["job_description_text"] = jd_input

    action_col1, action_col2 = st.columns([3, 1])
    with action_col1:
        run_clicked = st.button("Analyze Resume & Match Job", type="primary", width="stretch")
    with action_col2:
        if st.button("Reset All", width="stretch", key="reset_matcher_page"):
            reset_session_state()
            st.rerun()

    if run_clicked:
        if parsed is None:
            st.warning("Please upload a valid PDF or DOCX resume first.")
        else:
            with st.spinner("Running AI extraction, Python job matching, and recommendations..."):
                try:
                    resume_analysis = analyze_resume_with_gemini(
                        parsed.text,
                        model_name=st.session_state["selected_model"],
                        prompt_version=st.session_state["prompt_version"],
                    )
                    job_analysis = analyze_job_description_with_gemini(
                        jd_input,
                        model_name=st.session_state["selected_model"],
                    )
                    match_result = calculate_job_match(resume_analysis, job_analysis)

                    try:
                        improvements = generate_resume_recommendations(
                            resume_analysis,
                            job_analysis,
                            match_result,
                            model_name=st.session_state["selected_model"],
                        )
                    except (GeminiServiceError, InputValidationError) as rec_exc:
                        st.warning(
                            f"Using rule-based recommendations because AI suggestions failed: {rec_exc}"
                        )
                        improvements = build_fallback_recommendations(
                            resume_analysis, job_analysis, match_result
                        )

                    st.session_state["resume_analysis"] = resume_analysis
                    st.session_state["job_analysis"] = job_analysis
                    st.session_state["match_result"] = match_result
                    st.session_state["improvements"] = improvements
                    st.success("Analysis complete!")
                except (GeminiServiceError, InputValidationError) as exc:
                    st.error(str(exc))

    match_result: Optional[JobMatchResult] = st.session_state.get("match_result")
    resume_analysis: Optional[ResumeAnalysis] = st.session_state.get("resume_analysis")
    job_analysis: Optional[JobDescriptionAnalysis] = st.session_state.get("job_analysis")
    improvements: Optional[ResumeImprovements] = st.session_state.get("improvements")

    if match_result and resume_analysis and job_analysis:
        st.divider()
        st.subheader("Results Dashboard")

        top_m1, top_m2, top_m3, top_m4 = st.columns(4)
        top_m1.metric("Match Score", f"{match_result.match_score:.1f}%")
        top_m2.metric(
            "Required Matched",
            f"{len(match_result.matched_required_skills)} / {match_result.total_required_skills}",
        )
        top_m3.metric("Partially Supported", len(match_result.partially_supported_skills))
        top_m4.metric("Missing Required", len(match_result.missing_required_skills))

        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.plotly_chart(build_match_score_chart(match_result.match_score), width="stretch")
        with chart_col2:
            st.plotly_chart(build_skill_comparison_chart(match_result), width="stretch")

        st.subheader("Skill Gap Analysis")
        gap1, gap2, gap3 = st.columns(3)
        with gap1:
            st.markdown("**Matched Required Skills**")
            render_skill_chips(match_result.matched_required_skills, "chip-match", "No matched skills yet.")
        with gap2:
            st.markdown("**Partially Supported Skills**")
            if match_result.partially_supported_skills:
                partial_names = [p.required_skill for p in match_result.partially_supported_skills]
                render_skill_chips(partial_names, "chip-partial", "")
                for p in match_result.partially_supported_skills:
                    st.caption(f"• **{p.required_skill}**: {p.reason}")
            else:
                st.caption("None identified.")
        with gap3:
            st.markdown("**Missing Required Skills**")
            render_skill_chips(match_result.missing_required_skills, "chip-missing", "No missing required skills!")

        with st.expander("Relevant Projects & Candidate Profile Details", expanded=False):
            if match_result.relevant_projects:
                st.markdown("**Projects Relevant to This Job**")
                for proj in match_result.relevant_projects:
                    st.write(f"• **{proj.title}** — matched: {', '.join(proj.matched_technologies)}")
            render_resume_profile(resume_analysis)

        if improvements:
            st.subheader("AI Resume Improvement Recommendations")
            render_recommendation_cards(improvements)

        report_text = format_analysis_report_txt(
            resume=resume_analysis,
            job=job_analysis,
            match_result=match_result,
            improvements=improvements,
        )
        st.download_button(
            label="Download Full Analysis Report (.txt)",
            data=report_text,
            file_name="resume_match_report.txt",
            mime="text/plain",
            type="primary",
        )


def render_evaluation_page() -> None:
    """Render the 10-case automated evaluation suite and prompt engineering viewer."""
    st.header("Evaluation & Prompt Engineering")
    st.write(
        "Run the 10-case synthetic benchmark suite to measure real skill extraction precision, "
        "recall, F1-score, match-score correctness, and error-handling reliability."
    )

    ctrl1, ctrl2, ctrl3 = st.columns([2, 2, 1])
    with ctrl1:
        eval_mode = st.radio(
            "Evaluation Mode",
            options=["Deterministic Pipeline (Offline)", "Live Gemini API"],
            horizontal=True,
        )
    with ctrl2:
        eval_prompt_ver = st.selectbox(
            "Prompt Version to Evaluate",
            options=["STRUCTURED_JSON", "DETAILED", "BASIC"],
        )
    with ctrl3:
        st.write("")
        run_eval = st.button("Run 10-Case Evaluation", type="primary", width="stretch")

    use_live = eval_mode == "Live Gemini API"
    if use_live and not config.is_api_key_configured():
        st.warning("Configure GEMINI_API_KEY in .env before running Live Gemini API evaluation.")

    if run_eval:
        with st.spinner("Executing all 10 evaluation test cases..."):
            summary = run_evaluation_suite(
                use_live_gemini=use_live,
                model_name=st.session_state["selected_model"],
                prompt_version=eval_prompt_ver,
            )
            st.session_state["eval_summary"] = summary

    summary: Optional[EvaluationSummary] = st.session_state.get("eval_summary")
    if summary is not None:
        st.caption(f"Mode: **{summary.mode}** | Prompt Version: **{summary.prompt_version}**")
        e1, e2, e3, e4, e5 = st.columns(5)
        e1.metric("Cases Passed", f"{summary.passed_cases} / {summary.total_cases}")
        e2.metric("Avg Precision", f"{summary.avg_precision_pct:.1f}%")
        e3.metric("Avg Recall", f"{summary.avg_recall_pct:.1f}%")
        e4.metric("Avg F1-Score", f"{summary.avg_f1_pct:.1f}%")
        e5.metric("Error Handling", f"{summary.error_handling_pass_rate_pct:.1f}%")

        st.metric("Match Score Correctness", f"{summary.match_score_accuracy_pct:.1f}%")

        rows = [
            {
                "Case ID": r.case_id,
                "Category": r.category,
                "Status": "PASS" if r.passed else "FAIL",
                "Precision": f"{r.precision * 100:.1f}%" if r.precision is not None else "-",
                "Recall": f"{r.recall * 100:.1f}%" if r.recall is not None else "-",
                "F1-Score": f"{r.f1_score * 100:.1f}%" if r.f1_score is not None else "-",
                "Expected Score": f"{r.expected_match_score:.1f}%" if r.expected_match_score is not None else "-",
                "Actual Score": f"{r.actual_match_score:.1f}%" if r.actual_match_score is not None else "-",
                "Details": r.details,
            }
            for r in summary.results
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.divider()
    st.subheader("Prompt Engineering Templates (prompts/resume_prompt.txt)")
    selected_ver = st.selectbox(
        "Inspect Prompt Version",
        options=["BASIC", "DETAILED", "STRUCTURED_JSON"],
        index=2,
    )
    try:
        prompt_text = load_prompt_template("resume_prompt.txt", version=selected_ver)
        st.code(prompt_text, language="text")
    except GeminiServiceError as exc:
        st.error(str(exc))


def render_about_page() -> None:
    """Render project architecture, stack, and security details."""
    st.header("About This Project")
    st.write(
        "**AI Resume Analyzer and Job Matcher** is a beginner-friendly Generative AI project built "
        "with Python, Streamlit, and the official `google-genai` SDK."
    )
    st.markdown(
        """
        #### Key Design Principles
        - **No Hallucination:** Gemini extracts strictly stated facts and returns `null` for missing fields.
        - **Transparent Scoring:** Python normalizes equivalent skills (e.g., `ReactJS` → `react`) and computes:
          `Match Score = (Matched Required Skills / Total Required Skills) * 100`.
        - **Security First:** API keys are loaded from `.env` only, uploaded files stay in memory (never saved permanently),
          and resume text is wrapped in untrusted-data tags to resist prompt injection.
        """
    )


def render_sidebar() -> str:
    """Render navigation and safe model configuration in the sidebar."""
    with st.sidebar:
        st.title("Navigation")
        page = st.radio(
            "Go to",
            options=["Home", "Resume Analysis", "Job Matching", "Evaluation", "About"],
            label_visibility="collapsed",
        )

        st.divider()
        st.subheader("AI Settings")

        if st.button("Check Supported Models", width="stretch"):
            try:
                models = list_available_models()
                st.session_state["available_models"] = models
                if models:
                    st.success(f"Found {len(models)} Gemini model(s).")
                else:
                    st.warning("No Gemini models returned for this API key.")
            except GeminiServiceError as exc:
                st.error(str(exc))

        model_options = st.session_state.get("available_models") or [
            config.GEMINI_MODEL,
            "gemini-2.5-flash",
            "gemini-2.0-flash",
        ]
        # Preserve unique options while keeping current selection
        unique_options = list(dict.fromkeys([st.session_state["selected_model"], *model_options]))
        st.session_state["selected_model"] = st.selectbox(
            "Gemini Model",
            options=unique_options,
        )
        st.session_state["prompt_version"] = st.selectbox(
            "Resume Prompt Version",
            options=["STRUCTURED_JSON", "DETAILED", "BASIC"],
        )

        if config.is_api_key_configured():
            st.caption("API Key Status: Configured via `.env`")
        else:
            st.warning("API Key Status: Not set in `.env`")

    return page


def main() -> None:
    init_session_state()
    inject_custom_css()
    page = render_sidebar()

    if page == "Home":
        render_home_page()
    elif page == "Resume Analysis":
        render_resume_analysis_page()
    elif page == "Job Matching":
        render_job_matching_page()
    elif page == "Evaluation":
        render_evaluation_page()
    else:
        render_about_page()


if __name__ == "__main__":
    main()
