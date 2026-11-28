"""
Data models and interfaces for NOVA Text-to-Speech (TTS).
"""

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional, Protocol, Any


class TTSStatus(str, Enum):
    IDLE = "idle"
    INITIALIZING = "initializing"
    READY = "ready"
    GENERATING = "generating"
    ERROR = "error"
    SHUTDOWN = "shutdown"


@dataclass(frozen=True)
class VoiceReference:
    """
    Configuration for speaker voice cloning.
    """
    audio_path: str
    transcript: Optional[str] = None
    speaker_id: Optional[str] = None
    x_vector_only_mode: bool = False

    def validate(self) -> None:
        p = Path(self.audio_path)
        if not p.is_file():
            raise FileNotFoundError(f"Reference audio file not found: {self.audio_path}")
        if p.stat().st_size == 0:
            raise ValueError(f"Reference audio file is empty: {self.audio_path}")


@dataclass(frozen=True)
class TTSResult:
    """
    Result of a speech synthesis generation.
    """
    audio_path: str
    sample_rate: int
    duration: float
    text: str
    processing_time: float
    real_time_factor: float
    model_name: str
    voice_cloned: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


class TTSEngine(Protocol):
    """
    Protocol defining the interface for NOVA TTS engines.
    """

    def initialize(self) -> None:
        """Load models and initialize resources."""
        ...

    def generate(
        self,
        text: str,
        output_path: Optional[str] = None,
        voice_ref: Optional[VoiceReference] = None,
        language: str = "English",
        **kwargs: Any,
    ) -> TTSResult:
        """Generate speech audio from input text."""
        ...

    def set_default_voice(self, voice_ref: VoiceReference) -> None:
        """Set default voice reference for voice cloning."""
        ...

    def shutdown(self) -> None:
        """Release all model and runtime resources cleanly."""
        ...
