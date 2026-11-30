"""
Unit tests for NOVA Text-to-Speech (TTS) shared models and AudioPlayer integration.
"""

import pytest
from pathlib import Path

from nova.tts.models import (
    TTSEngine,
    TTSResult,
    VoiceReference,
    TTSStatus,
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
            model_name="Phonon-31M",
            voice_cloned=False,
        )
        assert res.audio_path == "/tmp/test.wav"
        assert res.sample_rate == 24000
        assert res.duration == 3.5
        assert res.real_time_factor == 0.34
        assert res.voice_cloned is False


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
