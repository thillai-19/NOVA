import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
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

    # Text-to-Speech (TTS) Settings
    tts_engine: str = os.getenv("NOVA_TTS_ENGINE", "phonon")
    tts_voice_name: str = os.getenv("NOVA_TTS_VOICE_NAME", "Samantha")
    tts_rate: int = _get_int_env("NOVA_TTS_RATE", 165)
    tts_model_name: str = os.getenv("NOVA_TTS_MODEL_NAME", "Qwen/Qwen3-TTS-12Hz-0.6B-Base")
    tts_python_path: Optional[str] = os.getenv("NOVA_TTS_PYTHON_PATH", None)
    tts_voice_audio_path: str = os.getenv("NOVA_TTS_VOICE_AUDIO_PATH", "assets/voice_reference.wav")
    tts_voice_transcript: Optional[str] = os.getenv("NOVA_TTS_VOICE_TRANSCRIPT", None)
    tts_timeout: float = _get_float_env("NOVA_TTS_TIMEOUT", 120.0)

    # Phonon TTS Settings
    phonon_model_name: str = os.getenv("NOVA_PHONON_MODEL_NAME", "gradium/phonon-31m-en")
    phonon_device: str = os.getenv("NOVA_PHONON_DEVICE", "auto")
    phonon_voice: Optional[str] = os.getenv("NOVA_PHONON_VOICE", None)
    phonon_streaming: bool = os.getenv("NOVA_PHONON_STREAMING", "true").lower() in ("true", "1", "yes")

    # Storage & Persistence Settings
    data_dir: Path = Path(os.getenv("NOVA_DATA_DIR", "data"))
    db_path: Path = Path(os.getenv("NOVA_DB_PATH", "data/nova.db"))
    audio_dir: Path = Path(os.getenv("NOVA_AUDIO_DIR", "data/audio"))


settings = Settings()