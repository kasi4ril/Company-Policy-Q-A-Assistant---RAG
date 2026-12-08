#Small environment-based configuration surface."""
import os

from dotenv import load_dotenv

from app.services.generation import LLMSettings

# Load developer-local configuration when present; process environment values
# still take precedence. The .env file is git-ignored.

load_dotenv()


def get_port() -> int:

    #Grab the port from PORT (defaults to 8000).

    raw_port = os.getenv("PORT", "8000")
    try:
        port = int(raw_port)
    except ValueError as exc:
        raise ValueError("PORT must be an integer") from exc
    if not 1 <= port <= 65535:
        raise ValueError("PORT must be between 1 and 65535")
    return port


def get_llm_settings() -> LLMSettings:

    """Load LLM settings from env vars (or our local .env during dev).
    I cap the timeout at 50s so retrieval + LLM + validation always finish
    within the 60-second request limit.
    """
    try:
        timeout_seconds = float(os.getenv("LLM_TIMEOUT_SECONDS", "35"))
    except ValueError as exc:
        raise ValueError("LLM_TIMEOUT_SECONDS must be numeric") from exc
    if not 1 <= timeout_seconds <= 50:
        raise ValueError("LLM_TIMEOUT_SECONDS must be between 1 and 50")
    return LLMSettings(
        base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip(),
        api_key=os.getenv("LLM_API_KEY", "").strip(),
        model=os.getenv("LLM_MODEL", "").strip(),
        timeout_seconds=timeout_seconds,
    )
