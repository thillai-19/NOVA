"""
Unit tests for NativeTTSClient and speech text cleaning.
"""

import os
from pathlib import Path
from unittest.mock import patch, MagicMock
import pytest

from nova.tts.native_client import NativeTTSClient, clean_text_for_speech
from nova.tts.models import TTSStatus, VoiceReference


def test_clean_text_for_speech():
    raw = "Hello **world**! # Title with `code` and 😊 smiley.\n- Item 1 & Item 2 at 100%"
    cleaned = clean_text_for_speech(raw)
    assert "world" in cleaned
    assert "**" not in cleaned
    assert "#" not in cleaned
    assert "`code`" not in cleaned
    assert "😊" not in cleaned
    assert "Item 1 and Item 2 at 100 percent" in cleaned


def test_native_tts_initialization():
    client = NativeTTSClient(voice_name="Samantha", rate=160)
    assert client.voice_name == "Samantha"
    assert client.rate == 160
    assert client.status == TTSStatus.IDLE

    with patch("shutil.which", return_value="/usr/bin/say"):
        client._say_bin = "/usr/bin/say"
        client.initialize()
        assert client.status == TTSStatus.READY


def test_native_tts_generate_empty_raises():
    client = NativeTTSClient()
    with pytest.raises(ValueError, match="empty or whitespace-only"):
        client.generate("   ")


@patch("subprocess.run")
@patch("soundfile.info")
def test_native_tts_generate_success(mock_sf_info, mock_subproc, tmp_path):
    mock_info = MagicMock()
    mock_info.duration = 2.4
    mock_info.samplerate = 24000
    mock_sf_info.return_value = mock_info

    out_wav = tmp_path / "out.wav"
    out_wav.write_bytes(b"RIFFdummydata")

    client = NativeTTSClient(output_dir=str(tmp_path))
    client._say_bin = "/usr/bin/say"
    client._afconvert_bin = "/usr/bin/afconvert"

    result = client.generate("Hello from native TTS!", output_path=str(out_wav))

    assert result.audio_path == str(out_wav)
    assert result.duration == 2.4
    assert result.sample_rate == 24000
    assert result.voice_cloned is False
    assert "Samantha" in result.model_name
    assert client.status == TTSStatus.READY

    # Verify that 'say' was called with rate parameter
    first_call_args = mock_subproc.call_args_list[0][0][0]
    assert "-r" in first_call_args
    assert "165" in first_call_args


def test_native_tts_shutdown():
    client = NativeTTSClient()
    client.shutdown()
    assert client.status == TTSStatus.SHUTDOWN
