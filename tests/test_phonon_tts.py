"""
Unit tests for PhononTTSClient and AudioPlayer streaming integration.
All unit tests run offline using mocks without requiring network or model downloads.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from nova.audio.player import AudioPlayer
from nova.tts.models import TTSStatus, VoiceReference
from nova.tts.phonon_client import PhononTTSClient


class TestPhononTTSClient:
    """Unit tests for PhononTTSClient initialization, synthesis, and streaming."""

    def test_client_initialization_defaults(self):
        client = PhononTTSClient()
        assert client.status == TTSStatus.IDLE
        assert client.model_name == "gradium/phonon-31m-en"
        assert client.device == "auto"
        assert client.voice == "default"
        assert client.lang == "en"

    @patch("ptts.TTS")
    def test_client_initialize_loads_model_once(self, mock_ptts_tts):
        mock_instance = MagicMock()
        mock_instance.sample_rate = 24000
        mock_instance.device = "Metal (Apple M2 Pro)"
        mock_instance.voices = ["default"]
        mock_ptts_tts.return_value = mock_instance

        client = PhononTTSClient(device="metal")
        client.initialize()

        assert client.status == TTSStatus.READY
        assert client.sample_rate == 24000
        assert "Metal" in client.loaded_device
        mock_ptts_tts.assert_called_once_with(lang="en", device="metal")

        # Second call must reuse the model and not re-instantiate
        client.initialize()
        mock_ptts_tts.assert_called_once()

    @patch("ptts.TTS")
    def test_client_initialize_failure_raises(self, mock_ptts_tts):
        mock_ptts_tts.side_effect = RuntimeError("Failed to load weights")
        client = PhononTTSClient()

        with pytest.raises(RuntimeError, match="Phonon TTS initialization failed"):
            client.initialize()

        assert client.status == TTSStatus.ERROR

    def test_client_generate_empty_text_raises(self):
        client = PhononTTSClient()
        with pytest.raises(ValueError, match="empty or whitespace-only"):
            client.generate("")

        with pytest.raises(ValueError, match="empty or whitespace-only"):
            client.generate("   \n\t  ")

    @patch("ptts.TTS")
    def test_client_generate_success(self, mock_ptts_tts, tmp_path):
        mock_instance = MagicMock()
        mock_instance.sample_rate = 24000
        mock_instance.device = "Metal (Apple M2 Pro)"
        mock_instance.save.return_value = 2.45
        mock_ptts_tts.return_value = mock_instance

        out_wav = tmp_path / "test_out.wav"
        client = PhononTTSClient(output_dir=str(tmp_path))

        result = client.generate("Hello from Phonon!", output_path=str(out_wav))

        assert result.audio_path == str(out_wav)
        assert result.sample_rate == 24000
        assert result.duration == 2.45
        assert result.text == "Hello from Phonon!"
        assert result.voice_cloned is False
        assert "Phonon-31M" in result.model_name
        assert client.status == TTSStatus.READY
        mock_instance.save.assert_called_once()

    @patch("ptts.TTS")
    def test_client_generate_reuses_loaded_model(self, mock_ptts_tts, tmp_path):
        mock_instance = MagicMock()
        mock_instance.sample_rate = 24000
        mock_instance.device = "cpu"
        mock_instance.save.return_value = 1.0
        mock_ptts_tts.return_value = mock_instance

        client = PhononTTSClient(output_dir=str(tmp_path))
        client.generate("Call 1", output_path=str(tmp_path / "1.wav"))
        client.generate("Call 2", output_path=str(tmp_path / "2.wav"))

        # Model should only have been instantiated once
        mock_ptts_tts.assert_called_once()
        assert mock_instance.save.call_count == 2

    @patch("ptts.TTS")
    def test_client_generate_custom_voice(self, mock_ptts_tts, tmp_path):
        mock_instance = MagicMock()
        mock_instance.sample_rate = 24000
        mock_instance.device = "cpu"
        mock_instance.save.return_value = 1.2
        mock_ptts_tts.return_value = mock_instance

        client = PhononTTSClient(voice="custom_speaker", output_dir=str(tmp_path))
        client.generate("Custom voice test", output_path=str(tmp_path / "c.wav"))

        mock_instance.save.assert_called_once_with(
            str(tmp_path / "c.wav"),
            "Custom voice test",
            voice="custom_speaker",
        )

    @patch("ptts.TTS")
    def test_client_voice_reference_override(self, mock_ptts_tts, tmp_path):
        mock_instance = MagicMock()
        mock_instance.sample_rate = 24000
        mock_instance.device = "cpu"
        mock_instance.save.return_value = 1.0
        mock_ptts_tts.return_value = mock_instance

        ref_file = tmp_path / "ref.wav"
        ref_file.write_bytes(b"dummy")
        voice_ref = VoiceReference(audio_path=str(ref_file), speaker_id="speaker_42")

        client = PhononTTSClient(output_dir=str(tmp_path))
        client.set_default_voice(voice_ref)
        assert client.voice == "speaker_42"

        client.generate("Testing speaker id override", output_path=str(tmp_path / "s.wav"))
        mock_instance.save.assert_called_once_with(
            str(tmp_path / "s.wav"),
            "Testing speaker id override",
            voice="speaker_42",
        )

    @patch("ptts.TTS")
    def test_client_stream_chunks_yields_audio(self, mock_ptts_tts):
        mock_instance = MagicMock()
        mock_stream = MagicMock()

        chunk_1 = np.ones((1920,), dtype=np.float32) * 0.1
        chunk_2 = np.ones((1920,), dtype=np.float32) * 0.2
        mock_stream.__iter__.return_value = [chunk_1, chunk_2]

        mock_instance.stream.return_value = mock_stream
        mock_ptts_tts.return_value = mock_instance

        client = PhononTTSClient()
        chunks = list(client.stream_chunks("Streaming utterance"))

        assert len(chunks) == 2
        assert np.allclose(chunks[0], 0.1)
        assert np.allclose(chunks[1], 0.2)
        mock_stream.close.assert_called_once()

    @patch("ptts.TTS")
    def test_client_stream_chunks_closes_on_cancellation(self, mock_ptts_tts):
        mock_instance = MagicMock()
        mock_stream = MagicMock()

        chunk_1 = np.ones((1920,), dtype=np.float32)
        chunk_2 = np.ones((1920,), dtype=np.float32)
        mock_stream.__iter__.return_value = iter([chunk_1, chunk_2])

        mock_instance.stream.return_value = mock_stream
        mock_ptts_tts.return_value = mock_instance

        client = PhononTTSClient()
        gen = client.stream_chunks("Cancelling utterance")

        # Read only 1 chunk and close the generator
        first_chunk = next(gen)
        assert len(first_chunk) == 1920
        gen.close()

        # AudioStream must be cleanly closed
        mock_stream.close.assert_called_once()

    @patch("ptts.TTS")
    def test_client_shutdown(self, mock_ptts_tts):
        mock_instance = MagicMock()
        mock_ptts_tts.return_value = mock_instance

        client = PhononTTSClient()
        client.initialize()
        assert client.status == TTSStatus.READY

        client.shutdown()
        assert client.status == TTSStatus.SHUTDOWN
        assert client._model is None


class TestAudioPlayerStreaming:
    """Unit tests for AudioPlayer chunk streaming and interruption."""

    @patch("nova.audio.player.sd.OutputStream")
    def test_play_stream_success(self, mock_output_stream_cls):
        mock_stream = MagicMock()
        mock_output_stream_cls.return_value.__enter__.return_value = mock_stream

        player = AudioPlayer()
        chunks = [
            np.zeros((1920,), dtype=np.float32),
            np.ones((1920,), dtype=np.float32),
        ]

        success, err = player.play_stream(chunks, sample_rate=24000)

        assert success is True
        assert err is None
        assert mock_stream.write.call_count == 2
        mock_output_stream_cls.assert_called_once_with(
            samplerate=24000,
            channels=1,
            dtype="float32",
        )

    @patch("nova.audio.player.sd.OutputStream")
    def test_play_stream_stop_interruption(self, mock_output_stream_cls):
        mock_stream = MagicMock()
        mock_output_stream_cls.return_value.__enter__.return_value = mock_stream

        player = AudioPlayer()

        def chunk_gen():
            yield np.zeros((1920,), dtype=np.float32)
            player.stop()  # Trigger stop after first chunk
            yield np.zeros((1920,), dtype=np.float32)
            yield np.zeros((1920,), dtype=np.float32)

        success, err = player.play_stream(chunk_gen(), sample_rate=24000)

        assert success is True
        assert err is None
        # Should stop immediately and not play all 3 chunks
        assert mock_stream.write.call_count == 1

    @patch("nova.audio.player.sd.OutputStream")
    def test_play_stream_error_handling(self, mock_output_stream_cls):
        mock_output_stream_cls.side_effect = RuntimeError("PortAudio device error")

        player = AudioPlayer()
        chunks = [np.zeros((1920,), dtype=np.float32)]

        success, err = player.play_stream(chunks, sample_rate=24000)

        assert success is False
        assert "PortAudio device error" in err


class TestPhononPipelineStreamingIntegration:
    """Verifies VoicePipeline interaction with Phonon streaming enabled."""

    @patch("nova.audio.player.sd.OutputStream")
    @patch("ptts.TTS")
    def test_pipeline_text_interaction_uses_streaming(self, mock_ptts_tts, mock_output_stream_cls, tmp_path):
        from nova.core.pipeline import VoicePipeline, PipelineState

        # Setup mock ptts.TTS
        mock_instance = MagicMock()
        mock_instance.sample_rate = 24000
        mock_instance.device = "Metal (Apple M2 Pro)"
        mock_stream = MagicMock()
        mock_stream.__iter__.return_value = [
            np.zeros((1920,), dtype=np.float32),
            np.zeros((1920,), dtype=np.float32),
        ]
        mock_instance.stream.return_value = mock_stream
        mock_ptts_tts.return_value = mock_instance

        # Setup mock sounddevice stream
        mock_sd_stream = MagicMock()
        mock_output_stream_cls.return_value.__enter__.return_value = mock_sd_stream

        # Setup mock ConversationManager
        mock_conv_mgr = MagicMock()
        mock_llm_res = MagicMock()
        mock_llm_res.text = "Streaming test answer from LLM"
        mock_conv_mgr.process_message.return_value = mock_llm_res

        client = PhononTTSClient(output_dir=str(tmp_path))
        player = AudioPlayer()

        pipeline = VoicePipeline(
            conversation_manager=mock_conv_mgr,
            tts=client,
            player=player,
            audio_dir=tmp_path,
        )

        assistant_texts = []
        states = []
        result = pipeline.run_text_interaction(
            conversation_id="conv-streaming-001",
            text="Hello streaming",
            on_assistant_text=lambda t: assistant_texts.append(t),
            state_callback=lambda s: states.append(s),
        )

        assert result.success is True
        assert result.assistant_text == "Streaming test answer from LLM"
        assert assistant_texts == ["Streaming test answer from LLM"]
        assert PipelineState.PLAYING in states
        assert PipelineState.COMPLETED in states

        # Verify streaming audio output occurred
        assert mock_sd_stream.write.call_count == 2
        mock_stream.close.assert_called_once()
        # Verify audio file was saved
        assert Path(result.generated_audio_path).is_file()

