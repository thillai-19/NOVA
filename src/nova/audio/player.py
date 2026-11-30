import logging
from pathlib import Path
from typing import Iterable, Optional
import numpy as np
import sounddevice as sd
import soundfile as sf

logger = logging.getLogger(__name__)


class AudioPlayer:
    """Audio playback engine supporting both complete files and live chunk streaming."""

    def __init__(self):
        self._stop_requested = False

    def play(self, source: str) -> tuple[bool, str | None]:
        """Plays complete audio file from disk."""
        if not Path(source).is_file():
            return False, "Exception: FileNotFoundError"

        try:
            data, sample_rate = sf.read(source, dtype="float32")
        except Exception as e:
            return False, f"Unreadable audio file: {e}"

        try:
            self._stop_requested = False
            sd.play(data, samplerate=sample_rate)
            sd.wait()
        except Exception as e:
            return False, f"PlayBack Error: {e}"

        return True, None

    def play_stream(
        self,
        chunks: Iterable[np.ndarray],
        sample_rate: int = 24000,
    ) -> tuple[bool, str | None]:
        """
        Streams audio chunks directly to the output device as they arrive.
        Allows instant start of speech playback without waiting for complete utterance synthesis.
        """
        self._stop_requested = False
        try:
            with sd.OutputStream(
                samplerate=sample_rate,
                channels=1,
                dtype="float32",
            ) as stream:
                for chunk in chunks:
                    if self._stop_requested:
                        logger.info("Streaming audio playback interrupted by stop request.")
                        break

                    data = np.asarray(chunk, dtype=np.float32)
                    if data.ndim == 1:
                        data = data.reshape(-1, 1)

                    if data.size > 0:
                        stream.write(data)

            return True, None
        except Exception as e:
            logger.error(f"Stream playback error: {e}")
            return False, f"StreamPlayBack Error: {e}"

    def stop(self) -> None:
        """Halts any active file-based or streaming audio playback."""
        self._stop_requested = True
        try:
            sd.stop()
        except Exception:
            pass