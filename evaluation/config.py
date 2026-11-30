from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
RAG_ENV_FILE = PROJECT_ROOT / "MedicRAG" /".env"
# EVAL_ENV_FILE = EVAL_DIR / ".env.eval"


class EvaluationSettings(BaseSettings):

    # Judge provider: "gemini" or "ollama"
    PROVIDER: Literal["gemini", "ollama"] = "gemini"

    # Gemini Judge Settings (uses EVAL_ prefix in app/.env or evaluation/.env.eval)
    GEMINI_API_KEY: str | None = None
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    MAX_OUTPUT_TOKENS: int = 4096
    TEMPERATURE: float = 0.0

    # Optional Fallback Ollama Judge Settings
    OLLAMA_HOST: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3.1:8b"
    NUM_CTX: int = 8192
    NUM_PREDICT: int = 1024

    model_config = SettingsConfigDict(
        env_prefix="EVAL_",
        env_file=RAG_ENV_FILE,
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


eval_settings = EvaluationSettings()