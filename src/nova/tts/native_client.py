"""
Fast, native Text-to-Speech client using macOS system speech synthesis.
Provides sub-second local speech synthesis without MLX or voice-cloning complexity.
"""

import os
import re
import time
import uuid
import shutil
import logging
import subprocess
from pathlib import Path
from typing import Optional, Any

import soundfile as sf

from .models import TTSEngine, TTSResult, TTSStatus, VoiceReference

logger = logging.getLogger(__name__)


def clean_text_for_speech(text: str) -> str:
    """
    Cleans text for natural speech synthesis:
    - Removes markdown syntax (bold, italics, headers, code blocks).
    - Removes emojis and special unicode symbols.
    - Expands common abbreviations and symbols for natural pronunciation.
    - Normalizes list items and punctuation for smooth conversational cadence.
    """
    # Remove code blocks and inline code
    text = re.sub(r"```[\s\S]*?```", "", text)
    text = re.sub(r"`[^`]*`", "", text)
    # Remove markdown headers, bold, italics, links
    text = re.sub(r"#+\s*", "", text)
    text = re.sub(r"[*_~]", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # Remove emojis (surrogate pairs and emoji unicode ranges)
    text = re.sub(r"[\U00010000-\U0010ffff]", "", text)
    text = re.sub(r"[\u2600-\u27bf]", "", text)

    # Convert markdown bullet lists to natural conversational flow
    text = re.sub(r"^\s*[-*•]\s+", "", text, flags=re.MULTILINE)

    # Naturalize symbols
    text = re.sub(r"\s*&\s*", " and ", text)
    text = re.sub(r"(\d+)%", r"\1 percent", text)

    # Naturalize technical abbreviations and acronyms
    replacements = [
        (r"\bAI\b", "A.I."),
        (r"\bLLM\b", "L.L.M."),
        (r"\bAPI\b", "A.P.I."),
        (r"\bUI\b", "U.I."),
        (r"\be\.g\.,?", "for example,"),
        (r"\bi\.e\.,?", "that is,"),
        (r"\betc\.", "etcetera"),
        (r"\bvs\.", "versus"),
    ]
    for pattern, repl in replacements:
        text = re.sub(pattern, repl, text)

    # Normalize punctuation sequences
    text = re.sub(r"\?+", "?", text)
    text = re.sub(r"!+", "!", text)
    text = re.sub(r"\.{4,}", "...", text)
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


class NativeTTSClient(TTSEngine):
    """
    High-speed native TTS engine for macOS using the built-in system synthesizer.
    Produces high-fidelity 24kHz WAV audio in ~0.5s with zero GPU/model overhead.
    """

    def __init__(
        self,
        voice_name: str = "Samantha",
        rate: int = 165,
        output_dir: Optional[str] = None,
        sample_rate: int = 24000,
    ):
        self.voice_name = voice_name
        self.rate = rate
        self.output_dir = Path(output_dir) if output_dir else Path("data/audio")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.sample_rate = sample_rate
        self._status = TTSStatus.IDLE
        self._say_bin = shutil.which("say")
        self._afconvert_bin = shutil.which("afconvert")

    @property
    def status(self) -> TTSStatus:
        return self._status

    def initialize(self) -> None:
        """Verifies system speech tools are available."""
        if not self._say_bin:
            logger.warning("macOS 'say' command not found. Native TTS requires macOS.")
            self._status = TTSStatus.ERROR
            raise RuntimeError("macOS 'say' binary is not available.")
        self._status = TTSStatus.READY
        logger.info(f"NativeTTSClient initialized successfully (Voice: {self.voice_name}).")

    def set_default_voice(self, voice_ref: VoiceReference) -> None:
        """Optional hook to satisfy TTSEngine protocol."""
        if voice_ref and voice_ref.speaker_id:
            self.voice_name = voice_ref.speaker_id

    def generate(
        self,
        text: str,
        output_path: Optional[str] = None,
        voice_ref: Optional[VoiceReference] = None,
        language: str = "English",
        **kwargs: Any,
    ) -> TTSResult:
        """
        Synthesizes speech from text into a WAV file in sub-second latency.
        """
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty or whitespace-only.")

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

        voice = self.voice_name
        if voice_ref and voice_ref.speaker_id:
            voice = voice_ref.speaker_id

        rate = kwargs.get("rate", self.rate)

        # Use temporary AIFF for say, then convert to 24kHz LEI16 WAV
        temp_aiff = out_file.parent / f"temp_{uuid.uuid4().hex[:8]}.aiff"

        try:
            cmd_say = ["say"]
            if voice:
                cmd_say.extend(["-v", voice])
            if rate:
                cmd_say.extend(["-r", str(rate)])
            cmd_say.extend(["-o", str(temp_aiff), clean_text])

            subprocess.run(cmd_say, check=True, capture_output=True, timeout=15)

            # Convert to target sample rate WAV
            if self._afconvert_bin and temp_aiff.is_file():
                cmd_convert = [
                    "afconvert",
                    "-f", "WAVE",
                    "-d", f"LEI16@{self.sample_rate}",
                    str(temp_aiff),
                    str(out_file),
                ]
                subprocess.run(cmd_convert, check=True, capture_output=True, timeout=15)
            elif temp_aiff.is_file():
                # Fallback if afconvert missing: move AIFF
                shutil.move(str(temp_aiff), str(out_file))

            # Inspect audio duration
            duration = 0.0
            sr = self.sample_rate
            if out_file.is_file() and out_file.stat().st_size > 0:
                try:
                    info = sf.info(str(out_file))
                    duration = info.duration
                    sr = info.samplerate
                except Exception:
                    duration = max(0.5, len(clean_text.split()) / 2.5)

            proc_time = time.perf_counter() - t0
            rtf = proc_time / duration if duration > 0 else 0.0
            self._status = TTSStatus.READY

            logger.info(
                f"Native TTS generated {duration:.2f}s audio in {proc_time:.2f}s "
                f"(RTF: {rtf:.2f}x) -> {out_file.name}"
            )

            return TTSResult(
                audio_path=str(out_file),
                sample_rate=sr,
                duration=duration,
                text=text,
                processing_time=proc_time,
                real_time_factor=rtf,
                model_name=f"macOS-TTS ({voice})",
                voice_cloned=False,
            )

        except Exception as e:
            self._status = TTSStatus.ERROR
            logger.error(f"Native TTS synthesis failed: {e}")
            raise RuntimeError(f"Native TTS generation failed: {e}") from e

        finally:
            if temp_aiff.is_file():
                try:
                    temp_aiff.unlink()
                except Exception:
                    pass

    def shutdown(self) -> None:
        """Clean shutdown hook."""
        self._status = TTSStatus.SHUTDOWN
