import soundfile as sf
import numpy as np
from pathlib import Path


class AudioValidator:
    def __init__(
        self,
        expected_sample_rate: int = 16000,
        expected_channels: int = 1,
        expected_subtype: str = "PCM_16",
        min_duration: float = 0.0,
        allowed_formats: tuple[str, ...] = ("WAV",),
        silence_threshold: float = 1e-4,
    ):
        self.expected_sample_rate = expected_sample_rate
        self.expected_channels = expected_channels
        self.expected_subtype = expected_subtype.upper()
        self.min_duration = min_duration
        self.allowed_formats = [f.upper() for f in allowed_formats]
        self.silence_threshold = silence_threshold

    def validate(self, file_path: str) -> tuple[bool, list[str]]:
        errors = []
        
        # 1. check path status
        if not Path(file_path).is_file():
            return False,["Exception: FileNotFoundError"]

        # 2. Check readability & header metadata
        try:
            info = sf.info(file_path)
        except Exception as e:
            return False, [f"Unreadable audio file: {e}"]

        if  info.samplerate != self.expected_sample_rate:
            errors.append(f"Sample rate mismatch: Expected {self.expected_sample_rate}Hz, got {info.samplerate}Hz")

        if info.channels != self.expected_channels:
            errors.append(f"Channel mismatch: Expected {self.expected_channels} channel(s), got {info.channels} channel(s)")

        if info.duration <= self.min_duration:
            errors.append(f"Duration error: Duration {info.duration:.2f}s is below minimum {self.min_duration}s")

        if info.format.upper() not in self.allowed_formats:
            errors.append(f"Format error: Format '{info.format}' not in {self.allowed_formats}")
            
        if info.subtype.upper() != self.expected_subtype:
            errors.append(f"Subtype Error: expected '{self.expected_subtype}', got {info.subtype}")
        
        if errors:
            return False,errors
            
        data,_ = sf.read(file_path)
        
        if data.size == 0:
            errors.append("Empty audio: audio data contains 0 samples")
        elif not np.isfinite(data).all():
            errors.append("Invalid audio samples: data contains NaN or infinite values")
        elif np.max(np.abs(data)) < self.silence_threshold:
            errors.append("Audio is silent (below silence threshold)")

        return len(errors)==0 , errors