import tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
from nova.audio import AudioValidator


def generate_tone(sample_rate: int, duration: float = 1.0, freq: float = 440.0) -> np.ndarray:
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype("float32")


def run_validation_tests() -> None:
    default_validator = AudioValidator()
    float_validator = AudioValidator(expected_subtype="FLOAT")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)

        # 1. Valid 16 kHz mono WAV (PCM_16)
        valid_path = tmp / "valid.wav"
        tone_16k = generate_tone(16000)
        sf.write(valid_path, tone_16k, 16000, subtype="PCM_16")

        # 2. 44.1 kHz WAV
        wrong_sr_path = tmp / "wrong_sr.wav"
        tone_44k = generate_tone(44100)
        sf.write(wrong_sr_path, tone_44k, 44100, subtype="PCM_16")

        # 3. Stereo WAV (2 channels)
        stereo_path = tmp / "stereo.wav"
        stereo_audio = np.column_stack([tone_16k, tone_16k])
        sf.write(stereo_path, stereo_audio, 16000, subtype="PCM_16")

        # 4. Empty WAV (0 samples)
        empty_path = tmp / "empty.wav"
        sf.write(empty_path, np.array([], dtype="float32"), 16000, subtype="PCM_16")

        # 5. Missing file (never written to disk)
        missing_path = tmp / "missing.wav"

        # 6. Silent WAV (all zeros)
        silent_path = tmp / "silent.wav"
        sf.write(silent_path, np.zeros(16000, dtype="float32"), 16000, subtype="PCM_16")

        # 7. Valid numerical signal saved as FLOAT subtype (rejected by default PCM_16 validator)
        float_valid_path = tmp / "float_valid.wav"
        sf.write(float_valid_path, tone_16k, 16000, subtype="FLOAT")

        # 8. WAV containing invalid numerical samples (NaN and inf)
        nan_inf_path = tmp / "nan_inf.wav"
        corrupt_tone = tone_16k.copy()
        corrupt_tone[100] = np.nan
        corrupt_tone[200] = np.inf
        sf.write(nan_inf_path, corrupt_tone, 16000, subtype="FLOAT")

        test_cases = [
            ("Valid 16 kHz mono WAV (PCM_16)", valid_path, default_validator, True),
            ("44.1 kHz WAV", wrong_sr_path, default_validator, False),
            ("Stereo WAV", stereo_path, default_validator, False),
            ("Empty WAV", empty_path, default_validator, False),
            ("Missing file", missing_path, default_validator, False),
            ("Silent WAV", silent_path, default_validator, False),
            ("FLOAT subtype WAV (rejected by default validator)", float_valid_path, default_validator, False),
            ("Invalid numerical samples (NaN/inf)", nan_inf_path, float_validator, False),
        ]

        print("Running AudioValidator Test Cases\n" + "=" * 35)
        for name, path, validator, expected_valid in test_cases:
            is_valid, errors = validator.validate(str(path))
            status = "PASS" if is_valid == expected_valid else "FAIL"
            print(f"[{status}] {name}")
            if errors:
                print(f"       Reasons: {errors}")
            assert is_valid == expected_valid, f"Unexpected result for {name}: got {is_valid}, expected {expected_valid}"

        print("\nAll validation test cases matched expectations!")


if __name__ == "__main__":
    run_validation_tests()