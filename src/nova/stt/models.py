from dataclasses import dataclass


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    language: str
    processing_time: float
    audio_duration: float
    audio_path: str
    model_path: str