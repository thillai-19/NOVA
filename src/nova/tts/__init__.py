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
from .phonon_client import (
    PhononTTSClient,
)

__all__ = [
    "TTSEngine",
    "TTSResult",
    "VoiceReference",
    "TTSStatus",
    "NativeTTSClient",
    "clean_text_for_speech",
    "PhononTTSClient",
]
