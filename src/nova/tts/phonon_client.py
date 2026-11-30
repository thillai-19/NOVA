"""
Phonon Text-to-Speech client using the official Gradium ptts runtime.
Provides fast, lightweight, and local 24kHz speech synthesis and streaming on Apple Silicon.
"""

import logging
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Generator, Optional

import numpy as np

from .models import TTSEngine, TTSResult, TTSStatus, VoiceReference
from .native_client import clean_text_for_speech

logger = logging.getLogger(__name__)


class PhononTTSClient(TTSEngine):
    """
    Phonon TTS engine wrapping the official Gradium ptts library.
    Initializes the model once, caches it in memory, and provides both
    full-file WAV synthesis and low-latency chunk streaming.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: str = "auto",
        voice: Optional[str] = None,
        lang: str = "en",
        output_dir: Optional[str] = None,
    ):
        self.model_name = model_name or "gradium/phonon-31m-en"
        self.device = device or "auto"
        self.voice = voice or "default"
        self.lang = lang or "en"
        self.output_dir = Path(output_dir) if output_dir else Path("data/audio")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._model = None
        self._lock = threading.Lock()
        self._status = TTSStatus.IDLE

    @property
    def status(self) -> TTSStatus:
        """Current operational status of the TTS engine."""
        return self._status

    @property
    def sample_rate(self) -> int:
        """Sample rate of generated audio (defaults to 24000 Hz)."""
        if self._model is not None:
            return getattr(self._model, "sample_rate", 24000)
        return 24000

    @property
    def loaded_device(self) -> str:
        """Name of the device the model is running on (e.g. 'Metal (Apple M2 Pro)', 'cpu')."""
        if self._model is not None:
            return str(getattr(self._model, "device", self.device))
        return self.device

    def initialize(self) -> None:
        """Loads model weights once and holds them in memory for reuse."""
        with self._lock:
            if self._model is not None:
                self._status = TTSStatus.READY
                return

            self._status = TTSStatus.INITIALIZING
            logger.info(f"Initializing Phonon TTS ({self.model_name}, device={self.device})...")
            t0 = time.perf_counter()

            try:
                import ptts

                # Initialize official ptts.TTS
                kwargs: dict[str, Any] = {"lang": self.lang}
                if self.device != "auto":
                    kwargs["device"] = self.device
                if self.voice and self.voice != "default":
                    kwargs["voice"] = self.voice

                self._model = ptts.TTS(**kwargs)
                init_time = time.perf_counter() - t0
                self._status = TTSStatus.READY
                logger.info(
                    f"Phonon TTS initialized in {init_time:.2f}s "
                    f"(Device: {self.loaded_device}, Sample Rate: {self.sample_rate}Hz)"
                )
            except Exception as e:
                self._status = TTSStatus.ERROR
                logger.error(f"Failed to initialize Phonon TTS: {e}")
                raise RuntimeError(f"Phonon TTS initialization failed: {e}") from e

    def _ensure_model(self) -> None:
        """Ensures the model is loaded before inference."""
        if self._model is None:
            self.initialize()

    def set_default_voice(self, voice_ref: VoiceReference) -> None:
        """Configures the default voice reference."""
        if voice_ref and voice_ref.speaker_id:
            self.voice = voice_ref.speaker_id

    def generate(
        self,
        text: str,
        output_path: Optional[str] = None,
        voice_ref: Optional[VoiceReference] = None,
        language: str = "English",
        **kwargs: Any,
    ) -> TTSResult:
        """
        Synthesizes complete speech from input text into a WAV file.
        Reuses the loaded model instance across subsequent calls.
        """
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty or whitespace-only.")

        self._ensure_model()
        self._status = TTSStatus.GENERATING
        t0 = time.perf_counter()

        clean_text = clean_text_for_speech(text)
        if not clean_text:
            clean_text = text.strip()

        if not output_path:
            stamp = int(time.time() * 1000)
            output_path = str(self.output_dir / f"nova_{stamp}_{uuid.uuid4().hex[:6]}.wav")

        out_file = Path(output_path).resolve()
        out_file.parent.mkdir(parents=True, exist_ok=True)

        target_voice = self.voice
        if voice_ref and voice_ref.speaker_id:
            target_voice = voice_ref.speaker_id
        if kwargs.get("voice"):
            target_voice = str(kwargs["voice"])

        try:
            voice_arg = target_voice if target_voice != "default" else None
            duration = self._model.save(str(out_file), clean_text, voice=voice_arg)

            proc_time = time.perf_counter() - t0
            rtf = proc_time / duration if duration > 0 else 0.0
            self._status = TTSStatus.READY

            logger.info(
                f"Phonon TTS synthesized {duration:.2f}s audio in {proc_time:.3f}s "
                f"(RTF: {rtf:.3f}x) -> {out_file.name}"
            )

            return TTSResult(
                audio_path=str(out_file),
                sample_rate=self.sample_rate,
                duration=duration,
                text=text,
                processing_time=proc_time,
                real_time_factor=rtf,
                model_name=f"Phonon-31M ({self.loaded_device})",
                voice_cloned=False,
            )
        except Exception as e:
            self._status = TTSStatus.ERROR
            logger.error(f"Phonon synthesis failed: {e}")
            raise RuntimeError(f"Phonon generation failed: {e}") from e

    def stream_chunks(
        self,
        text: str,
        voice: Optional[str] = None,
    ) -> Generator[np.ndarray, None, None]:
        """
        Yields sequential 24kHz float32 audio chunks as they are generated.
        Guarantees AudioStream is cleanly closed upon cancellation or exit.
        """
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty or whitespace-only.")

        self._ensure_model()
        self._status = TTSStatus.GENERATING

        clean_text = clean_text_for_speech(text)
        if not clean_text:
            clean_text = text.strip()

        target_voice = voice or self.voice
        voice_arg = target_voice if target_voice != "default" else None

        audio_stream = None
        try:
            audio_stream = self._model.stream(clean_text, voice=voice_arg)
            for chunk in audio_stream:
                yield chunk
        finally:
            if audio_stream is not None and hasattr(audio_stream, "close"):
                try:
                    audio_stream.close()
                except Exception as e:
                    logger.debug(f"Error closing Phonon audio stream: {e}")
            self._status = TTSStatus.READY

    def shutdown(self) -> None:
        """Releases the loaded model and cleans up runtime resources."""
        with self._lock:
            self._model = None
            self._status = TTSStatus.SHUTDOWN
            logger.info("Phonon TTS client shut down cleanly.")
