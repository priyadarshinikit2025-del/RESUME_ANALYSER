"""Central configuration for the AI Resume Analyzer and Job Matcher."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Base directory of the project
BASE_DIR = Path(__file__).resolve().parent

# Load environment variables from .env if the file exists
load_dotenv(dotenv_path=BASE_DIR / ".env")

# Directory paths
PROMPTS_DIR = BASE_DIR / "prompts"
SAMPLE_DATA_DIR = BASE_DIR / "sample_data"
TESTS_DIR = BASE_DIR / "tests"

# Gemini API configuration (kept configurable and never hardcoded)
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_MODEL = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL

# File upload validation limits
ALLOWED_EXTENSIONS = {"pdf", "docx"}
MAX_FILE_SIZE_MB = 5
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

# Input and API safety limits
MIN_RESUME_CHARS = 30
MIN_JOB_DESC_CHARS = 20
MAX_TEXT_CHARS_FOR_AI = 25000
MAX_API_RETRIES = 2
API_RETRY_DELAY_SECONDS = 1.5
API_TIMEOUT_SECONDS = 30


def get_gemini_api_key() -> str:
    """Return the Gemini API key from environment variables, or an empty string."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    return api_key.strip()


def is_api_key_configured() -> bool:
    """Check whether a non-placeholder Gemini API key is configured."""
    key = get_gemini_api_key()
    return bool(key) and key != "your_gemini_api_key_here"
