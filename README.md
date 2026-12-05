# AI Resume Analyzer and Job Matcher

An AI-powered web application built with **Python**, **Streamlit**, and the **Google Gemini API (`google-genai` SDK)** that helps students and job applicants analyze their resumes, calculate transparent job-match scores, identify missing or partially supported skills, and receive grounded resume improvement suggestions.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Problem Statement](#problem-statement)
3. [Objectives](#objectives)
4. [Features](#features)
5. [Technology Stack](#technology-stack)
6. [System Architecture](#system-architecture)
7. [Project Structure](#project-structure)
8. [Installation Instructions](#installation-instructions)
9. [API Configuration](#api-configuration)
10. [How to Run](#how-to-run)
11. [Evaluation Results](#evaluation-results)
12. [Failure-Case Examples](#failure-case-examples)
13. [Screenshots](#screenshots)
14. [Future Enhancements](#future-enhancements)

---

## Project Overview

Applying for internships and entry-level tech roles often leaves students guessing why their resume did not match a job description. **AI Resume Analyzer and Job Matcher** combines structured LLM extraction (using Google Gemini) with deterministic Python skill normalization and scoring so every percentage, skill gap, and recommendation is transparent, verifiable, and beginner-friendly.

---

## Problem Statement

Manual resume screening is slow, and generic AI chat prompts often hallucinate missing skills or invent inconsistent percentage scores. Students need a structured tool that:
- Extracts only factual information present in their resume (`null` when absent).
- Normalizes equivalent skill names (e.g., `ReactJS` and `React.js` → `react`, `Postgres` → `postgresql`).
- Computes an exact, explainable match score in Python rather than asking an LLM to guess a number.

---

## Objectives

- Parse PDF and DOCX resumes safely in memory with strict file validation.
- Use prompt engineering (`BASIC`, `DETAILED`, and `STRUCTURED_JSON`) and Pydantic schema validation to extract structured JSON from Gemini.
- Calculate transparent job-match scores, matched/missing/partially supported skills, and relevant projects.
- Generate grounded improvement tips without fabricating achievements, grades, or experience.
- Evaluate extraction accuracy and error-handling reliability using a 10-case benchmark dataset.

---

## Features

- **Clean Blue & White Dashboard:** Multi-page Streamlit UI (`Home`, `Resume Analysis`, `Job Matching`, `Evaluation`, `About`).
- **Safe Resume Upload:** Supports `.pdf` and `.docx` up to 5 MB in memory (never saved permanently to disk), with optional extracted-text preview.
- **Structured AI Extraction:** Extracts candidate name, email, education, technical skills, soft skills, projects, work experience, and certifications using `google-genai`.
- **Transparent Python Match Scoring:**
  $$\text{Match Score} = \left(\frac{\text{Matched Required Skills}}{\text{Total Required Skills}}\right) \times 100$$
- **Skill Normalization & Partial Support:** Resolves common aliases (`py`, `Python 3`, `Scikit Learn`, `GenAI`) and flags adjacent/context-mentioned skills separately from exact matches.
- **Interactive Plotly Charts:** Match Score gauge indicator and Skill Comparison bar chart.
- **AI Improvement Cards & Fallback:** Actionable strengths, weak sections, project tips, skills to learn, and formatting suggestions, plus an offline rule-based fallback if API quota fails.
- **Downloadable Report:** Export the full analysis as a `.txt` report.
- **10-Case Evaluation Suite:** Computes Precision, Recall, F1-score, Match Score Correctness, and Error-Handling Pass Rate from actual test runs.

---

## Technology Stack

- **Language:** Python 3.10+
- **Web UI:** Streamlit
- **Generative AI:** Google Gemini API via the official `google-genai` SDK
- **Document Parsing:** `pypdf` (PDF), `python-docx` (DOCX)
- **Validation:** Pydantic v2
- **Data & Visualization:** Pandas, Plotly
- **Testing:** Pytest
- **Configuration:** `python-dotenv`

---

## System Architecture

```mermaid
flowchart LR
    U[User Uploads PDF/DOCX + Job Description] --> P[resume_parser.py<br/>Validate & Extract In-Memory]
    P --> G[gemini_analyzer.py<br/>google-genai + Prompt Templates]
    G --> V[validator.py<br/>Pydantic Schema Validation]
    V --> M[job_matcher.py<br/>Skill Normalization & Exact Score]
    M --> R[recommendations.py<br/>Grounded AI Tips + TXT Report]
    R --> UI[app.py<br/>Streamlit + Plotly Dashboard]
```

---

## Project Structure

```text
AI-Resume-Analyzer/
├── .streamlit/
│   └── config.toml
├── modules/
│   ├── __init__.py
│   ├── resume_parser.py
│   ├── validator.py
│   ├── gemini_analyzer.py
│   ├── job_matcher.py
│   ├── recommendations.py
│   └── evaluation.py
├── prompts/
│   ├── resume_prompt.txt
│   ├── matching_prompt.txt
│   └── improvement_prompt.txt
├── sample_data/
│   ├── sample_resume.txt
│   └── sample_jobs.json
├── tests/
│   ├── test_parser.py
│   ├── test_validation.py
│   ├── test_matcher.py
│   └── test_evaluation.py
├── app.py
├── config.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Installation Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/priyadarshinikit2025-del/RESUME_ANALYSER.git
   cd RESUME_ANALYSER
   ```
   *(If you are inside the parent workspace folder containing `AI-Resume-Analyzer/`, navigate to that directory.)*

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # On Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # On macOS/Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## API Configuration

1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
   *(On Windows PowerShell: `Copy-Item .env.example .env`)*

2. Open `.env` and add your Google Gemini API key from Google AI Studio:
   ```env
   GEMINI_API_KEY=your_real_api_key_here
   GEMINI_MODEL=gemini-2.5-flash
   ```

3. **Security Notes:**
   - `.env` is listed in `.gitignore` and must never be committed to GitHub.
   - Use the **Check Supported Models** button in the app sidebar to inspect models available to your API key.

---

## How to Run

### Start the Streamlit Web App
```bash
streamlit run app.py
```

### Run Automated Tests (`pytest`)
```bash
pytest tests -v
```

---

## Evaluation Results

The **Evaluation** page and `tests/test_evaluation.py` execute **10 labeled synthetic test cases (`TC01`–`TC10`)** stored in `sample_data/sample_jobs.json`.

### Verified Offline Deterministic Pipeline Benchmark (`pytest tests -v`: 35 passed)
| Metric | Measured Result |
|---|---|
| Total Test Cases Executed | `10 / 10` passed |
| Avg Skill Extraction Precision | `100.0%` |
| Avg Skill Extraction Recall | `100.0%` |
| Avg F1-Score | `100.0%` |
| Match Score Correctness | `100.0%` |
| Error-Handling Pass Rate | `100.0%` |

You can also switch the **Evaluation Mode** in the Streamlit UI to **Live Gemini API** (once `.env` is configured) to compare `BASIC`, `DETAILED`, and `STRUCTURED_JSON` prompt versions against live model responses.

---

## Failure-Case Examples

The application handles all negative and edge cases cleanly with user-friendly messages instead of crashing:

| Failure Case | Trigger Condition | Application Behavior |
|---|---|---|
| Unsupported file format | Uploading `.txt`, `.jpg`, or `.exe` | Raises `ResumeParsingError` listing allowed `.pdf`/`.docx` formats |
| Empty / scanned PDF | PDF with 0 extractable characters | Detects empty text and prompts user for a text-based PDF or DOCX |
| Corrupted PDF / DOCX | Truncated or invalid binary bytes | Catches `PdfReadError` / `BadZipFile` and displays a friendly message |
| Empty or gibberish JD | Blank text, < 20 chars, or random numbers | Raises `InputValidationError` before calling Gemini |
| Irrelevant JD | Non-job text (e.g., cooking recipe) | Flagged via `is_valid_job_description=false` and rejected cleanly |
| Missing / invalid API key | Unset `.env` or HTTP 401/403 | Displays setup hint without retrying or leaking secret values |
| Rate limit / timeout | HTTP 429 or network timeout | Retries up to 2 times with delay, then returns a friendly error |
| Malformed AI JSON | Non-JSON text returned by model | Caught by `json.loads` / Pydantic validation with retry guidance |

---

## Screenshots

Add screenshots of your running app here before your final submission:
- `Home Dashboard` — Overview cards and API status
- `Resume Analysis` — Uploaded PDF preview and extracted candidate profile
- `Job Matching Dashboard` — Plotly match gauge, skill comparison chart, and recommendation cards
- `Evaluation Page` — 10-case benchmark table and metrics

---

## Future Enhancements

- Export formatted PDF analysis reports alongside TXT.
- Support batch comparison of one resume against multiple saved job descriptions.
- Add OCR fallback (e.g., Tesseract) for scanned image-only PDFs.
- Track prompt-version evaluation history across different Gemini models.
