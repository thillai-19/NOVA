"""
NOVA Text-to-Speech (TTS) module.
"""

from .models import (
    TTSEngine,
    TTSResult,
    VoiceReference,
    TTSStatus,
)
from .native_client import (
    NativeTTSClient,
    clean_text_for_speech,
)
from .client import (
    Qwen3TTSClient,
    TTSClientError,
)

__all__ = [
    "TTSEngine",
    "TTSResult",
    "VoiceReference",
    "TTSStatus",
    "NativeTTSClient",
    "clean_text_for_speech",
    "Qwen3TTSClient",
    "TTSClientError",
]
