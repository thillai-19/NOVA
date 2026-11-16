import sounddevice as sd
import soundfile as sf
import numpy as np


class AudioRecorder:
    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
    ):
        self.sample_rate = sample_rate
        self.channels = channels

    def record(self, duration: int, output_path: str):
        print("Recording started...")

        audio = sd.rec(
            int(duration * self.sample_rate),
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
        )

        sd.wait()

        print("Recording completed.")

        sf.write(
            output_path,
            audio,
            self.sample_rate,
        )

        print(f"Audio saved to {output_path}")

        return audio
