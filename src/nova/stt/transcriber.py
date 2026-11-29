import math
from pathlib import Path
import shutil
import subprocess
import time
import soundfile as sf
from .models import TranscriptionResult
from nova.core.config import settings


class SpeechToText:
    def __init__(
        self,
        model_path: str | Path | None = None,
        executable_path: str | Path | None = None,
        timeout: float | None = None,
        language: str | None = None,
    ):
        raw_model = model_path if model_path is not None else settings.whisper_model_path
        if not str(raw_model).strip():
            raise ValueError("Whisper model path must be a non-empty string or Path")
        
        self.model_path = Path(model_path if model_path is not None else settings.whisper_model_path)
        self.executable_path = str(executable_path if executable_path is not None else settings.whisper_executable_path)
        self.timeout = (timeout if timeout is not None else settings.whisper_timeout)
        self.language = (language if language is not None else settings.whisper_language)

    def _resolve_executable(self) -> str:
        if not self.executable_path or not self.executable_path.strip():
            raise ValueError("Whisper executable path must be a non-empty string")
        
        exe_path = Path(self.executable_path)
        if exe_path.is_file():
            return str(exe_path.resolve())

        resolved = shutil.which(self.executable_path)
        if resolved is None:
            raise FileNotFoundError(
                f"Whisper executable not found: {self.executable_path}"
            )
        return resolved

    def _validate_and_inspect(self, audio_file: Path) -> tuple[str, float]:
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError(
                f"Timeout must be a positive finite number, got {self.timeout}"
            )

        if not self.language or not self.language.strip():
            raise ValueError("Language must be a non-empty string")

        if not audio_file.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_file}")

        if audio_file.suffix.lower() != ".wav":
            raise ValueError(f"Expected a .wav file, got: {audio_file.name}")

        try:
            audio_info = sf.info(str(audio_file))
            audio_duration = float(audio_info.duration)
        except Exception as e:
            raise ValueError(f"Unable to read WAV audio metadata: {e}") from e

        if audio_duration <= 0:
            raise ValueError(f"Audio file has zero duration: {audio_file}")

        if not self.model_path.is_file():
            raise FileNotFoundError(f"Whisper model not found: {self.model_path}")

        resolved_exe = self._resolve_executable()
        return resolved_exe, audio_duration

    def transcribe(self, audio_path: str | Path) -> TranscriptionResult:
        audio_file = Path(audio_path)
        resolved_exe, audio_duration = self._validate_and_inspect(audio_file)

        resolved_audio = str(audio_file.resolve())
        resolved_model = str(self.model_path.resolve())

        cmd = [
            resolved_exe,
            "-m",
            resolved_model,
            "-f",
            resolved_audio,
            "-l",
            self.language,
            "--no-timestamps",
            "-np",
        ]

        start_time = time.perf_counter()
        try:
            completed = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                shell=False,
                check=False,
            )
        except subprocess.TimeoutExpired as e:
            raise TimeoutError(
                f"Whisper transcription timed out after {self.timeout}s"
            ) from e
        except OSError as e:
            raise RuntimeError(f"Failed to execute Whisper binary: {e}") from e

        processing_time = time.perf_counter() - start_time

        if completed.returncode != 0:
            stderr_msg = completed.stderr.strip() or "No error output"
            raise RuntimeError(
                f"Whisper exited with code {completed.returncode}: {stderr_msg}"
            )

        text = " ".join(completed.stdout.split())
        if not text:
            raise ValueError("Whisper returned an empty transcription")

        return TranscriptionResult(
            text=text,
            language=self.language,
            processing_time=processing_time,
            audio_duration=audio_duration,
            audio_path=resolved_audio,
            model_path=resolved_model,
        )


# Alias for backward compatibility and prompt naming conventions
WhisperTranscriber = SpeechToText
