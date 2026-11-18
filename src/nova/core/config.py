import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _get_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


@dataclass(frozen=True)
class Settings:
    app_name: str = "NOVA"
    environment: str = os.getenv("NOVA_ENV", "development")
    log_level: str = os.getenv("NOVA_LOG_LEVEL", "INFO")

    llm_provider: str = os.getenv("NOVA_LLM_PROVIDER", "ollama")
    llm_model: str = os.getenv("NOVA_LLM_MODEL", "qwen3:8b")
    llm_host: str = os.getenv("NOVA_LLM_HOST", "http://localhost:11434")
    llm_timeout: float = _get_float_env("NOVA_LLM_TIMEOUT", 60.0)
    llm_temperature: float = _get_float_env("NOVA_LLM_TEMPERATURE", 0.7)


settings = Settings()