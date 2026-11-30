from pathlib import Path
import math

import numpy as np
import sounddevice as sd
import soundfile as sf

from .device_manager import DeviceManager


class AudioRecorder:
    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        dtype: str = "float32",
        device: int | None = None,
    ):
        self.sample_rate = sample_rate
        self.channels = channels
        self.dtype = dtype
        self.device = device
        self.device_manager = DeviceManager()
        self._stream: sd.InputStream | None = None
        self._audio_chunks: list[np.ndarray] = []
        self._is_recording: bool = False

    @property
    def is_recording(self) -> bool:
        """Indicates whether an asynchronous recording stream is active."""
        return self._is_recording

    def start_recording(self, device: int | None = None) -> None:
        """Starts asynchronous audio recording stream."""
        if self._is_recording:
            return

        target_device = self.device if device is None else device

        is_valid, error = self.device_manager.validate_input_device(
            device=target_device,
            sample_rate=self.sample_rate,
            channels=self.channels,
            dtype=self.dtype,
        )

        if not is_valid:
            raise RuntimeError(f"Recording failed pre-flight check: {error}")

        self._audio_chunks = []
        self._is_recording = True

        def _callback(indata, frames, time_info, status):
            if self._is_recording:
                self._audio_chunks.append(indata.copy())

        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype=self.dtype,
                device=target_device,
                callback=_callback,
            )
            self._stream.start()
        except Exception as e:
            self._is_recording = False
            self._stream = None
            raise RuntimeError(f"Audio recording failed to start: {e}") from e

    def stop_recording(self, output_path: str | None = None) -> np.ndarray:
        """Stops active recording stream, concatenates chunks, and saves to file."""
        self._is_recording = False

        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            finally:
                self._stream = None

        if not self._audio_chunks:
            audio_data = np.zeros((0, self.channels), dtype=self.dtype)
        else:
            audio_data = np.concatenate(self._audio_chunks, axis=0)
            self._audio_chunks = []

        if output_path is not None:
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            sf.write(
                str(out_file),
                audio_data,
                self.sample_rate,
                subtype="PCM_16",
            )

        return audio_data

    def record(
        self,
        duration: float,
        output_path: str | None = None,
        device: int | None = None,
    ) -> np.ndarray:

        # Validate recording duration
        if (
            isinstance(duration, bool)
            or not isinstance(duration, (int, float))
            or not math.isfinite(duration)
            or duration <= 0
        ):
            raise ValueError(
                f"Recording duration must be a positive finite number, got {duration}"
            )

        num_samples = int(duration * self.sample_rate)

        if num_samples < 1:
            raise ValueError("Recording duration is too short to capture samples")

        # Use the constructor device unless explicitly overridden
        target_device = self.device if device is None else device

        # Validate microphone and recording configuration
        is_valid, error = self.device_manager.validate_input_device(
            device=target_device,
            sample_rate=self.sample_rate,
            channels=self.channels,
            dtype=self.dtype,
        )

        if not is_valid:
            raise RuntimeError(
                f"Recording failed pre-flight check: {error}"
            )

        # Capture audio
        try:
            audio_data = sd.rec(
                frames=num_samples,
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype=self.dtype,
                device=target_device,
            )

            sd.wait()

        except (sd.PortAudioError, RuntimeError, OSError) as e:
            # Attempt to stop any recording that may still be active
            try:
                sd.stop()
            except (sd.PortAudioError, RuntimeError, OSError):
                pass

            raise RuntimeError(
                f"Audio recording failed: {e}"
            ) from e

        # Save recording if an output path was provided
        if output_path is not None:
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)

            sf.write(
                str(out_file),
                audio_data,
                self.sample_rate,
                subtype="PCM_16",
            )

        return audio_data
