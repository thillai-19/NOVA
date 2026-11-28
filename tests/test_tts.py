"""
Unit and integration tests for NOVA Text-to-Speech (TTS) module.
"""

import json
import pytest
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

from nova.tts.models import (
    TTSEngine,
    TTSResult,
    VoiceReference,
    TTSStatus,
)
from nova.tts.client import (
    Qwen3TTSClient,
    TTSClientError,
)
from nova.audio.player import AudioPlayer


class TestTTSModels:
    """Tests for TTS data models and validation."""

    def test_voice_reference_validation_success(self, tmp_path):
        audio_file = tmp_path / "sample.wav"
        audio_file.write_bytes(b"RIFFdummydataWAVEfmt ")
        
        ref = VoiceReference(audio_path=str(audio_file), transcript="Hello world")
        ref.validate()  # Should not raise
        assert ref.audio_path == str(audio_file)
        assert ref.transcript == "Hello world"
        assert ref.x_vector_only_mode is False

    def test_voice_reference_file_not_found(self):
        ref = VoiceReference(audio_path="/non/existent/path.wav")
        with pytest.raises(FileNotFoundError, match="Reference audio file not found"):
            ref.validate()

    def test_voice_reference_empty_file(self, tmp_path):
        empty_file = tmp_path / "empty.wav"
        empty_file.touch()
        ref = VoiceReference(audio_path=str(empty_file))
        with pytest.raises(ValueError, match="Reference audio file is empty"):
            ref.validate()

    def test_tts_result_attributes(self):
        res = TTSResult(
            audio_path="/tmp/test.wav",
            sample_rate=24000,
            duration=3.5,
            text="Testing speech synthesis",
            processing_time=1.2,
            real_time_factor=0.34,
            model_name="Qwen3-TTS",
            voice_cloned=True,
        )
        assert res.audio_path == "/tmp/test.wav"
        assert res.sample_rate == 24000
        assert res.duration == 3.5
        assert res.real_time_factor == 0.34
        assert res.voice_cloned is True


class TestQwen3TTSClient:
    """Tests for Qwen3TTSClient worker process management and error handling."""

    def test_client_initialization_defaults(self):
        client = Qwen3TTSClient()
        assert client.status == TTSStatus.IDLE
        assert "Qwen3-TTS" in client.model_name
        assert client.default_voice is None

    def test_client_missing_python_path(self):
        client = Qwen3TTSClient(venv_python_path="/non/existent/python")
        with pytest.raises(FileNotFoundError, match="TTS virtualenv Python not found"):
            client._ensure_worker()

    def test_client_generate_empty_text_raises(self):
        client = Qwen3TTSClient()
        with pytest.raises(ValueError, match="Input text cannot be empty"):
            client.generate("")

    def test_client_generate_whitespace_raises(self):
        client = Qwen3TTSClient()
        with pytest.raises(ValueError, match="Input text cannot be empty"):
            client.generate("   \n\t  ")

    @patch("subprocess.Popen")
    def test_client_worker_handshake_and_ping(self, mock_popen):
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        # Handshake line
        mock_proc.stdout.readline.side_effect = [
            json.dumps({"status": "ready", "pid": 12345}) + "\n",
            json.dumps({"status": "ok", "id": "1", "data": "pong"}) + "\n",
        ]
        mock_popen.return_value = mock_proc

        client = Qwen3TTSClient(venv_python_path=str(Path.cwd()))
        res = client._send_command("ping")
        assert res == "pong"
        assert client.status == TTSStatus.READY
        client._process = None

    @patch("subprocess.Popen")
    def test_client_worker_crash_handling(self, mock_popen):
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.stdout.readline.side_effect = [
            json.dumps({"status": "ready", "pid": 12345}) + "\n",
            "",  # EOF indicates worker crash
        ]
        mock_proc.stderr.read.return_value = "SIGKILL: Out of memory"
        mock_popen.return_value = mock_proc

        client = Qwen3TTSClient(venv_python_path=str(Path.cwd()))
        with pytest.raises(TTSClientError, match="TTS worker exited unexpectedly"):
            client._send_command("generate", text="Hello")
        assert client.status == TTSStatus.ERROR
        client._process = None

    @patch("subprocess.Popen")
    def test_client_generate_success(self, mock_popen, tmp_path):
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        out_wav = tmp_path / "out.wav"
        mock_proc.stdout.readline.side_effect = [
            json.dumps({"status": "ready", "pid": 12345}) + "\n",
            json.dumps({
                "status": "ok",
                "id": "gen1",
                "data": {
                    "audio_path": str(out_wav),
                    "sample_rate": 24000,
                    "duration": 2.5,
                    "processing_time": 0.8,
                    "real_time_factor": 0.32,
                    "voice_cloned": True,
                    "model_name": "Qwen3-TTS-MLX",
                }
            }) + "\n",
        ]
        mock_popen.return_value = mock_proc

        client = Qwen3TTSClient(venv_python_path=str(Path.cwd()), output_dir=str(tmp_path))
        result = client.generate("Hello NOVA")
        assert result.audio_path == str(out_wav)
        assert result.duration == 2.5
        assert result.voice_cloned is True
        assert client.status == TTSStatus.READY
        client._process = None

    @patch("subprocess.Popen")
    def test_client_shutdown(self, mock_popen):
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.stdout.readline.side_effect = [
            json.dumps({"status": "ready", "pid": 12345}) + "\n",
            json.dumps({"status": "ok", "id": "shut", "data": "shutting down"}) + "\n",
        ]
        mock_popen.return_value = mock_proc

        client = Qwen3TTSClient(venv_python_path=str(Path.cwd()))
        client._ensure_worker()
        client.shutdown()
        assert client.status == TTSStatus.SHUTDOWN
        assert client._process is None


class TestAudioPlaybackIntegration:
    """Tests for AudioPlayer integration with TTS generated audio."""

    def test_play_missing_file_returns_error(self):
        player = AudioPlayer()
        success, err = player.play("/non/existent/file.wav")
        assert success is False
        assert "FileNotFoundError" in err

    def test_play_corrupt_file_returns_error(self, tmp_path):
        corrupt = tmp_path / "corrupt.wav"
        corrupt.write_bytes(b"not a valid wav file")
        player = AudioPlayer()
        success, err = player.play(str(corrupt))
        assert success is False
        assert "Unreadable audio file" in err
