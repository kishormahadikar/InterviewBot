from functools import lru_cache
from dotenv import load_dotenv
from pydantic import BaseSettings, Field, validator
from typing import Optional

# Load environment variables from a .env file into the environment.
# This allows settings to be provided via a .env file during development.
load_dotenv(override=False)


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables (or .env).
    Uses Pydantic v1 BaseSettings.
    """

    # Environment / debug flags
    APP_ENV: str = Field(default="development")
    DEBUG: bool = Field(default=True)

    # OpenAI / LLM configuration
    OPENAI_API_KEY: Optional[str] = Field(default=None)
    OPENAI_BASE_URL: str = Field(default="https://api.openai.com/v1")
    # For openai==0.27.8, gpt-3.5-turbo is a safe default model name
    OPENAI_MODEL_NAME: str = Field(default="gpt-3.5-turbo")

    # Upload limits
    MAX_UPLOAD_MB: int = Field(default=10)

    # Interview configuration
    MAX_QUESTIONS: int = Field(default=5)

    # Backward-compatible override for maximum questions per interview.
    # New preferred setting: INTERVIEW_MAX_QUESTIONS
    INTERVIEW_MAX_QUESTIONS: int = Field(default=20)

    # Pause between candidate answer and the next question (seconds)
    INTER_QUESTION_PAUSE_SECONDS: float = Field(default=5.0)

    # Debounce frames required to consider MULTIPLE_FACES a sustained event (to reduce false positives)
    VIDEO_MULTIFACE_DEBOUNCE_FRAMES: int = Field(default=3)

    # Proctoring / speech backend flags and thresholds
    PROCTORING_ENABLED: bool = Field(default=True)
    PROCTORING_FACE_ABSENCE_THRESHOLD_SECONDS: float = Field(default=1.5)
    PROCTORING_LOOK_AWAY_THRESHOLD: float = Field(default=1.5)

    # Backend speech support toggle (used by enhanced_speech_service / python_speech_service)
    BACKEND_SPEECH_ENABLED: bool = Field(default=True)

    # CORS / origins
    ALLOWED_ORIGINS: str = Field(default="*")

    class Config:
        env_file = ".env"
        case_sensitive = False

    @validator("OPENAI_API_KEY", pre=True, always=True)
    def validate_api_key(cls, v, values):
        """
        Enforce API key presence outside development environment.
        """
        env = values.get("APP_ENV", "development")
        if env != "development" and not v:
            raise ValueError("OPENAI_API_KEY must be set when APP_ENV is not development")
        return v


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return a cached Settings singleton instance.
    Use this function across the codebase to access application configuration.
    """
    return Settings()


__all__ = ["Settings", "get_settings"]
