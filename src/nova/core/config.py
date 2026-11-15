import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    app_name: str = "NOVA"
    environment: str = os.getenv("NOVA_ENV", "development")
    log_level: str = os.getenv("NOVA_LOG_LEVEL", "INFO")

    llm_provider: str = os.getenv(
        "NOVA_LLM_PROVIDER", "ollama"
    )

    ollama_model: str = os.getenv(
        "NOVA_OLLAMA_MODEL", "qwen3:8b"
    )


settings = Settings()
