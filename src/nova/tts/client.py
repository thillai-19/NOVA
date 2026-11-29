"""
Client implementation for communicating with the isolated TTS worker process.
"""

import atexit
import json
import logging
import os
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from .models import TTSEngine, TTSResult, VoiceReference, TTSStatus

logger = logging.getLogger(__name__)


class TTSClientError(RuntimeError):
    """Raised when the TTS client or worker encounters an error."""
    pass


class Qwen3TTSClient(TTSEngine):
    """
    Client managing the isolated Qwen3-TTS worker process running in .venv-tts.
    """

    def __init__(
        self,
        venv_python_path: Optional[str] = None,
        model_name: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        default_voice: Optional[VoiceReference] = None,
        worker_timeout: float = 120.0,
        output_dir: Optional[str] = None,
    ):
        project_root = Path(__file__).resolve().parents[3]
        if venv_python_path:
            self.python_path = Path(venv_python_path)
        else:
            self.python_path = project_root / ".venv-tts" / "bin" / "python"

        self.model_name = model_name
        self.default_voice = default_voice
        self.worker_timeout = worker_timeout
        self.output_dir = Path(output_dir or (project_root / "experiments" / "tts_output"))
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._process: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._status = TTSStatus.IDLE
        self._default_prompt_key: Optional[str] = None

        atexit.register(self.shutdown)

    @property
    def status(self) -> TTSStatus:
        return self._status

    def _ensure_worker(self) -> None:
        if self._process is not None and self._process.poll() is None:
            return

        if not self.python_path.exists():
            raise FileNotFoundError(
                f"TTS virtualenv Python not found at: {self.python_path}. "
                "Ensure .venv-tts is properly installed."
            )

        worker_script = Path(__file__).parent / "worker.py"
        logger.info(f"Spawning TTS worker with {self.python_path}...")
        self._status = TTSStatus.INITIALIZING

        self._process = subprocess.Popen(
            [str(self.python_path), str(worker_script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

        # Wait for worker handshake
        try:
            data = None
            while True:
                line = self._process.stdout.readline()  # type: ignore[union-attr]
                if not line:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    break
                except json.JSONDecodeError:
                    continue

            if not data or data.get("status") != "ready":
                raise TTSClientError(f"Unexpected worker handshake: {data}")
            logger.info(f"TTS Worker started successfully (PID: {data.get('pid')})")
        except Exception as e:
            self.shutdown()
            raise TTSClientError(f"Failed to start TTS worker: {e}") from e

        self._status = TTSStatus.READY

    def _send_command(self, action: str, **kwargs: Any) -> dict[str, Any]:
        with self._lock:
            self._ensure_worker()
            req_id = str(uuid.uuid4())
            req = {"action": action, "id": req_id, **kwargs}
            req_str = json.dumps(req) + "\n"

            try:
                self._process.stdin.write(req_str)  # type: ignore[union-attr]
                self._process.stdin.flush()  # type: ignore[union-attr]

                # Wait for response line
                res = None
                while True:
                    line = self._process.stdout.readline()  # type: ignore[union-attr]
                    if not line:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        res = json.loads(line)
                        break
                    except json.JSONDecodeError:
                        continue

                if res is None:
                    exit_code = self._process.poll()
                    stderr_output = self._process.stderr.read() if self._process.stderr else ""
                    self._status = TTSStatus.ERROR
                    raise TTSClientError(
                        f"TTS worker exited unexpectedly (code: {exit_code}). Details: {stderr_output}"
                    )

                if res.get("status") != "ok":
                    raise TTSClientError(res.get("error", "Unknown error from TTS worker"))
                return res.get("data", {})
            except Exception as e:
                logger.error(f"TTS command '{action}' failed: {e}")
                raise

    def initialize(self) -> None:
        """Initializes the worker and loads model weights."""
        logger.info(f"Initializing TTS Engine with model {self.model_name}...")
        self._send_command("init", model_name=self.model_name)
        self._status = TTSStatus.READY

        if self.default_voice:
            self.set_default_voice(self.default_voice)

    def set_default_voice(self, voice_ref: VoiceReference) -> None:
        """Configures and caches the default voice cloning reference."""
        voice_ref.validate()
        logger.info(f"Setting default voice reference: {voice_ref.audio_path}...")
        key = voice_ref.speaker_id or voice_ref.audio_path
        res = self._send_command(
            "create_voice_prompt",
            audio_path=voice_ref.audio_path,
            transcript=voice_ref.transcript,
            x_vector_only=voice_ref.x_vector_only_mode,
            prompt_key=key,
            set_default=True,
        )
        self._default_prompt_key = key
        self.default_voice = voice_ref
        logger.info(f"Default voice cached successfully under key '{key}'")

    def generate(
        self,
        text: str,
        output_path: Optional[str] = None,
        voice_ref: Optional[VoiceReference] = None,
        language: str = "English",
        **kwargs: Any,
    ) -> TTSResult:
        """Synthesizes speech for the provided text."""
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty or whitespace-only.")

        self._status = TTSStatus.GENERATING

        if not output_path:
            filename = f"tts_{int(time.time()*1000)}_{uuid.uuid4().hex[:6]}.wav"
            output_path = str(self.output_dir / filename)

        prompt_key = None
        ref_audio = None
        ref_text = None
        x_vec = False

        if voice_ref:
            voice_ref.validate()
            ref_audio = voice_ref.audio_path
            ref_text = voice_ref.transcript
            x_vec = voice_ref.x_vector_only_mode
            prompt_key = voice_ref.speaker_id or voice_ref.audio_path
        elif self._default_prompt_key:
            prompt_key = self._default_prompt_key

        try:
            data = self._send_command(
                "generate",
                text=text,
                output_path=output_path,
                language=language,
                prompt_key=prompt_key,
                ref_audio=ref_audio,
                ref_text=ref_text,
                x_vector_only=x_vec,
                do_sample=kwargs.get("do_sample", False),
                max_new_tokens=kwargs.get("max_new_tokens", None),
            )
            self._status = TTSStatus.READY
            return TTSResult(
                audio_path=data["audio_path"],
                sample_rate=data["sample_rate"],
                duration=data["duration"],
                text=text,
                processing_time=data["processing_time"],
                real_time_factor=data["real_time_factor"],
                model_name=data["model_name"],
                voice_cloned=data["voice_cloned"],
            )
        except Exception:
            self._status = TTSStatus.ERROR
            raise

    def shutdown(self) -> None:
        """Shuts down the persistent worker process cleanly."""
        if self._process is None:
            return

        logger.info("Shutting down TTS worker process...")
        try:
            if self._process.poll() is None:
                self._send_command("shutdown")
                self._process.wait(timeout=5.0)
        except Exception:
            try:
                self._process.terminate()
            except Exception:
                pass
        finally:
            self._process = None
            self._status = TTSStatus.SHUTDOWN
            logger.info("TTS worker process terminated.")
