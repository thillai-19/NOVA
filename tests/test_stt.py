from pathlib import Path
from unittest.mock import MagicMock, patch
import subprocess
import numpy as np
import pytest
import soundfile as sf
from nova.stt import SpeechToText, TranscriptionResult


@pytest.fixture
def stt_files(tmp_path: Path) -> tuple[Path, Path, Path]:
    audio_file = tmp_path / "sample.wav"
    samples = np.zeros(16000, dtype=np.float32)  # 1.0 second at 16 kHz
    sf.write(str(audio_file), samples, 16000, subtype="PCM_16")

    model_file = tmp_path / "ggml-small.en.bin"
    model_file.write_bytes(b"fakemodel")

    exe_file = tmp_path / "whisper-cli"
    exe_file.write_bytes(b"fakebinary")

    return audio_file, model_file, exe_file


@patch("nova.stt.transcriber.subprocess.run")
def test_transcribe_success(mock_run: MagicMock, stt_files: tuple[Path, Path, Path]):
    audio_file, model_file, exe_file = stt_files
    mock_run.return_value = subprocess.CompletedProcess(
        args=[],
        returncode=0,
        stdout="  Hello NOVA, how are you?  \n",
        stderr="",
    )

    stt = SpeechToText(model_path=model_file, executable_path=exe_file, language="en")
    result = stt.transcribe(audio_file)

    assert isinstance(result, TranscriptionResult)
    assert result.text == "Hello NOVA, how are you?"
    assert result.language == "en"
    assert result.processing_time >= 0.0
    assert result.audio_duration == pytest.approx(1.0, rel=1e-3)
    assert result.audio_path == str(audio_file.resolve())
    assert result.model_path == str(model_file.resolve())

    mock_run.assert_called_once()
    call_args, call_kwargs = mock_run.call_args
    assert isinstance(call_args[0], list)
    assert "--no-timestamps" in call_args[0]
    assert "-np" in call_args[0]
    assert call_kwargs["shell"] is False
    assert call_kwargs["timeout"] == 60.0


@pytest.mark.parametrize("bad_timeout", [0.0, -5.0, float("nan"), float("inf"), float("-inf")])
def test_non_finite_or_non_positive_timeout_raises(
    stt_files: tuple[Path, Path, Path], bad_timeout: float
):
    audio_file, model_file, exe_file = stt_files
    stt = SpeechToText(model_path=model_file, executable_path=exe_file, timeout=bad_timeout)

    with pytest.raises(ValueError, match="positive finite number"):
        stt.transcribe(audio_file)


def test_missing_audio_file_raises(stt_files: tuple[Path, Path, Path], tmp_path: Path):
    _, model_file, exe_file = stt_files
    stt = SpeechToText(model_path=model_file, executable_path=exe_file)

    with pytest.raises(FileNotFoundError, match="Audio file not found"):
        stt.transcribe(tmp_path / "nonexistent.wav")


def test_missing_model_file_raises(stt_files: tuple[Path, Path, Path], tmp_path: Path):
    audio_file, _, exe_file = stt_files
    stt = SpeechToText(model_path=tmp_path / "missing.bin", executable_path=exe_file)

    with pytest.raises(FileNotFoundError, match="Whisper model not found"):
        stt.transcribe(audio_file)


@patch("nova.stt.transcriber.shutil.which", return_value=None)
def test_missing_executable_raises(mock_which: MagicMock, stt_files: tuple[Path, Path, Path]):
    audio_file, model_file, _ = stt_files
    stt = SpeechToText(model_path=model_file, executable_path="nonexistent-whisper")

    with pytest.raises(FileNotFoundError, match="Whisper executable not found"):
        stt.transcribe(audio_file)


@patch(
    "nova.stt.transcriber.subprocess.run",
    side_effect=subprocess.TimeoutExpired(cmd=["whisper-cli"], timeout=60.0),
)
def test_timeout_raises(mock_run: MagicMock, stt_files: tuple[Path, Path, Path]):
    audio_file, model_file, exe_file = stt_files
    stt = SpeechToText(model_path=model_file, executable_path=exe_file)

    with pytest.raises(TimeoutError, match="timed out after 60.0s"):
        stt.transcribe(audio_file)


@patch("nova.stt.transcriber.subprocess.run")
def test_nonzero_exit_raises(mock_run: MagicMock, stt_files: tuple[Path, Path, Path]):
    audio_file, model_file, exe_file = stt_files
    mock_run.return_value = subprocess.CompletedProcess(
        args=[],
        returncode=1,
        stdout="",
        stderr="error: failed to load model",
    )

    stt = SpeechToText(model_path=model_file, executable_path=exe_file)
    with pytest.raises(RuntimeError, match="exited with code 1"):
        stt.transcribe(audio_file)


@patch("nova.stt.transcriber.subprocess.run")
def test_empty_transcription_raises(mock_run: MagicMock, stt_files: tuple[Path, Path, Path]):
    audio_file, model_file, exe_file = stt_files
    mock_run.return_value = subprocess.CompletedProcess(
        args=[],
        returncode=0,
        stdout="   \n\t  ",
        stderr="",
    )

    stt = SpeechToText(model_path=model_file, executable_path=exe_file)
    with pytest.raises(ValueError, match="empty transcription"):
        stt.transcribe(audio_file)
        
@patch("nova.stt.transcriber.subprocess.run")
@pytest.mark.parametrize("expected_duration", [0.5, 2.5, 4.0])
def test_audio_duration_extraction_various_lengths(
    mock_run: MagicMock,
    stt_files: tuple[Path, Path, Path],
    tmp_path: Path,
    expected_duration: float,
):
    _, model_file, exe_file = stt_files
    sample_rate = 16000
    wav_file = tmp_path / f"clip_{expected_duration}s.wav"
    samples = np.zeros(int(sample_rate * expected_duration), dtype=np.float32)
    sf.write(str(wav_file), samples, sample_rate, subtype="PCM_16")

    mock_run.return_value = subprocess.CompletedProcess(
        args=[],
        returncode=0,
        stdout="Testing duration extraction",
        stderr="",
    )

    stt = SpeechToText(model_path=model_file, executable_path=exe_file)
    result = stt.transcribe(wav_file)

    assert result.audio_duration == pytest.approx(expected_duration, rel=1e-3)


def test_corrupted_wav_header_raises(
    stt_files: tuple[Path, Path, Path], tmp_path: Path
):
    _, model_file, exe_file = stt_files
    corrupt_wav = tmp_path / "corrupt.wav"
    corrupt_wav.write_bytes(b"RIFFfakewavdata")

    stt = SpeechToText(model_path=model_file, executable_path=exe_file)
    with pytest.raises(ValueError, match="Unable to read WAV audio metadata"):
        stt.transcribe(corrupt_wav)


def test_zero_duration_wav_raises(
    stt_files: tuple[Path, Path, Path], tmp_path: Path
):
    _, model_file, exe_file = stt_files
    empty_wav = tmp_path / "empty.wav"
    sf.write(str(empty_wav), np.array([], dtype=np.float32), 16000, subtype="PCM_16")

    stt = SpeechToText(model_path=model_file, executable_path=exe_file)
    with pytest.raises(ValueError, match="zero duration"):
        stt.transcribe(empty_wav)