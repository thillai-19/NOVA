import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


def _get_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)

def _get_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


@dataclass(frozen=True)
class Settings:
    app_name: str = "NOVA"
    environment: str = os.getenv("NOVA_ENV", "development")
    log_level: str = os.getenv("NOVA_LOG_LEVEL", "INFO")
    
    # Whisper STT Settings
    whisper_model_path: Path = Path(os.getenv("NOVA_WHISPER_MODEL_PATH", "ggml-small.en.bin"))
    whisper_executable_path: str = os.getenv("NOVA_WHISPER_EXECUTABLE_PATH", "whisper-cli")
    whisper_timeout: float = _get_float_env("NOVA_WHISPER_TIMEOUT", 60.0)
    whisper_language: str = os.getenv("NOVA_WHISPER_LANGUAGE", "en")
    
    # Existing LLM Settings
    llm_provider: str = os.getenv("NOVA_LLM_PROVIDER", "ollama")
    llm_model: str = os.getenv("NOVA_LLM_MODEL", "qwen3:8b")
    llm_host: str = os.getenv("NOVA_LLM_HOST", "http://localhost:11434")
    llm_timeout: float = _get_float_env("NOVA_LLM_TIMEOUT", 60.0)
    llm_temperature: float = _get_float_env("NOVA_LLM_TEMPERATURE", 0.7)
    
    # Existing Embedding Settings
    embedding_provider:str = os.getenv("NOVA_EMBEDDING_PROVIDER","ollama")
    embedding_model:str = os.getenv("NOVA_EMBEDDING_MODEL","nomic-embed-text")
    embedding_dimensions: int = _get_int_env( "NOVA_EMBEDDING_DIMENSIONS", 768)
    embedding_timeout:float = _get_float_env("NOVA_EMBEDDING_TIMEOUT",30.0)
    memory_similarity_threshold: float = _get_float_env("NOVA_MEMORY_SIMILARITY_THRESHOLD", 0.48)


settings = Settings()