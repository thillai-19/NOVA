"""
Unit tests for NOVA Voice Pipeline Orchestration layer (Phase 7).
Validates end-to-end sequential lifecycle, conversation propagation,
failure handling at each subsystem boundary, and state transitions using mocks.
"""

import threading
import time
from unittest.mock import MagicMock, patch
import pytest

from nova.core.pipeline import (
    VoicePipeline,
    PipelineState,
    InteractionResult,
    PipelineTiming,
)
from nova.stt.models import TranscriptionResult
from nova.llm.models import LLMResponse
from nova.tts.models import TTSResult


@pytest.fixture
def mock_components(tmp_path):
    """Provides mocked pipeline components."""
    audio_dir = tmp_path / "pipeline_audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    dummy_wav = tmp_path / "dummy_user.wav"
    dummy_wav.write_bytes(b"RIFFdummydataWAVEfmt ")

    # Mock Recorder
    recorder = MagicMock()
    recorder.record.return_value = None

    # Mock Validator
    validator = MagicMock()
    validator.validate.return_value = (True, [])

    # Mock STT
    stt = MagicMock()
    stt.transcribe.return_value = TranscriptionResult(
        text="Hello NOVA, what is machine learning?",
        language="en",
        processing_time=0.45,
        audio_duration=3.2,
        audio_path=str(dummy_wav),
        model_path="/dummy/model.bin",
    )

    # Mock ConversationManager & Repository
    repo = MagicMock()
    repo.create_conversation.return_value = "conv-uuid-12345"

    conv_manager = MagicMock()
    conv_manager.repository = repo
    conv_manager.process_message.return_value = LLMResponse(
        text="Machine learning is a field of artificial intelligence.",
        model="qwen3:8b",
        processing_time=1.2,
        input_tokens=15,
        output_tokens=20,
        done=True,
    )

    # Mock TTS Client
    tts = MagicMock()
    tts_out_wav = tmp_path / "dummy_tts.wav"
    tts_out_wav.write_bytes(b"RIFFdummydataWAVEfmt ")
    tts.generate.return_value = TTSResult(
        audio_path=str(tts_out_wav),
        sample_rate=24000,
        duration=2.8,
        text="Machine learning is a field of artificial intelligence.",
        processing_time=0.85,
        real_time_factor=0.30,
        model_name="Phonon-31M",
        voice_cloned=True,
    )

    # Mock Player
    player = MagicMock()
    player.play.return_value = (True, None)

    return {
        "recorder": recorder,
        "validator": validator,
        "stt": stt,
        "conv_manager": conv_manager,
        "repo": repo,
        "tts": tts,
        "player": player,
        "audio_dir": audio_dir,
        "dummy_wav": dummy_wav,
        "tts_out_wav": tts_out_wav,
    }


@pytest.fixture
def pipeline(mock_components):
    return VoicePipeline(
        recorder=mock_components["recorder"],
        validator=mock_components["validator"],
        stt=mock_components["stt"],
        conversation_manager=mock_components["conv_manager"],
        tts=mock_components["tts"],
        player=mock_components["player"],
        audio_dir=mock_components["audio_dir"],
    )


class TestVoicePipelineSuccess:
    """Tests for successful end-to-end voice interactions."""

    def test_full_interaction_new_conversation(self, pipeline, mock_components):
        res = pipeline.run_interaction(record_duration=5.0)

        assert res.success is True
        assert res.state == PipelineState.COMPLETED
        assert res.conversation_id == "conv-uuid-12345"
        assert res.user_text == "Hello NOVA, what is machine learning?"
        assert res.assistant_text == "Machine learning is a field of artificial intelligence."
        assert res.error is None
        assert pipeline.state == PipelineState.IDLE

        # Verify component calls
        mock_components["recorder"].record.assert_called_once()
        mock_components["validator"].validate.assert_called_once()
        mock_components["stt"].transcribe.assert_called_once()
        mock_components["conv_manager"].process_message.assert_called_once_with(
            conversation_id="conv-uuid-12345",
            user_message="Hello NOVA, what is machine learning?",
        )
        mock_components["tts"].generate.assert_called_once()
        mock_components["player"].play.assert_called_once()

    def test_full_interaction_existing_conversation(self, pipeline, mock_components):
        res = pipeline.run_interaction(conversation_id="existing-conv-999")

        assert res.success is True
        assert res.conversation_id == "existing-conv-999"
        mock_components["repo"].create_conversation.assert_not_called()
        mock_components["conv_manager"].process_message.assert_called_once_with(
            conversation_id="existing-conv-999",
            user_message="Hello NOVA, what is machine learning?",
        )

    def test_interaction_with_pre_recorded_input_audio(self, pipeline, mock_components):
        input_file = mock_components["dummy_wav"]
        res = pipeline.run_interaction(input_audio_path=str(input_file))

        assert res.success is True
        mock_components["recorder"].record.assert_not_called()
        mock_components["validator"].validate.assert_called_once_with(str(input_file))

    def test_timing_information_recorded(self, pipeline):
        res = pipeline.run_interaction()
        timing = res.timing

        assert isinstance(timing, PipelineTiming)
        assert timing.total_duration > 0
        assert timing.record_duration >= 0
        assert timing.stt_duration >= 0
        assert timing.llm_duration >= 0
        assert timing.tts_duration >= 0
        assert timing.playback_duration >= 0


class TestVoicePipelineFailures:
    """Tests failure scenarios across each pipeline boundary."""

    def test_missing_conversation_manager_fails(self, mock_components):
        pipe = VoicePipeline(conversation_manager=None)
        res = pipe.run_interaction()

        assert res.success is False
        assert res.state == PipelineState.FAILED
        assert "ConversationManager is not configured" in res.error

    def test_recorder_runtime_error(self, pipeline, mock_components):
        mock_components["recorder"].record.side_effect = RuntimeError("Microphone hardware error")

        res = pipeline.run_interaction()
        assert res.success is False
        assert res.state == PipelineState.FAILED
        assert "Microphone hardware error" in res.error
        mock_components["stt"].transcribe.assert_not_called()

    def test_audio_validation_failure(self, pipeline, mock_components):
        mock_components["validator"].validate.return_value = (
            False,
            ["Duration error: Duration 0.00s is below minimum", "Empty audio"],
        )

        res = pipeline.run_interaction()
        assert res.success is False
        assert res.state == PipelineState.FAILED
        assert "Recorded audio failed validation" in res.error
        mock_components["stt"].transcribe.assert_not_called()

    def test_stt_subprocess_error(self, pipeline, mock_components):
        mock_components["stt"].transcribe.side_effect = RuntimeError("Whisper exited with code 1")

        res = pipeline.run_interaction()
        assert res.success is False
        assert res.state == PipelineState.FAILED
        assert "Whisper exited with code 1" in res.error
        mock_components["conv_manager"].process_message.assert_not_called()

    def test_stt_empty_transcription_stops_before_llm(self, pipeline, mock_components):
        mock_components["stt"].transcribe.return_value = TranscriptionResult(
            text="   ",
            language="en",
            processing_time=0.1,
            audio_duration=1.0,
            audio_path="/tmp/a.wav",
            model_path="/tmp/m.bin",
        )

        res = pipeline.run_interaction()
        assert res.success is False
        assert res.state == PipelineState.FAILED
        assert "empty text" in res.error
        mock_components["conv_manager"].process_message.assert_not_called()

    def test_llm_connection_failure(self, pipeline, mock_components):
        mock_components["conv_manager"].process_message.side_effect = ConnectionError("Ollama server unavailable")

        res = pipeline.run_interaction()
        assert res.success is False
        assert res.state == PipelineState.FAILED
        assert "Ollama server unavailable" in res.error
        mock_components["tts"].generate.assert_not_called()

    def test_tts_worker_crash_failure(self, pipeline, mock_components):
        mock_components["tts"].generate.side_effect = RuntimeError("TTS worker exited unexpectedly (code: -9)")

        res = pipeline.run_interaction()
        assert res.success is False
        assert res.state == PipelineState.FAILED
        assert "TTS worker exited unexpectedly" in res.error
        mock_components["player"].play.assert_not_called()

    def test_playback_error_failure(self, pipeline, mock_components):
        mock_components["player"].play.return_value = (False, "PortAudio device unavailable")

        res = pipeline.run_interaction()
        assert res.success is False
        assert res.state == PipelineState.FAILED
        assert "Audio playback failed" in res.error
        assert "PortAudio device unavailable" in res.error


class TestVoicePipelineLifecycleAndConcurrency:
    """Tests concurrency locking, recovery after failure, and cleanup."""

    def test_concurrent_interaction_is_rejected(self, pipeline, mock_components):
        # Hold execution during recording
        barrier = threading.Barrier(2)

        def slow_record(*args, **kwargs):
            barrier.wait()
            time.sleep(0.1)

        mock_components["recorder"].record.side_effect = slow_record

        t1 = threading.Thread(target=pipeline.run_interaction)
        t1.start()

        barrier.wait()  # Wait until t1 is actively in run_interaction

        # Second interaction attempted concurrently must raise RuntimeError
        with pytest.raises(RuntimeError, match="interaction is already in progress"):
            pipeline.run_interaction()

        t1.join()
        assert pipeline.state == PipelineState.IDLE

    def test_recovery_after_failed_interaction(self, pipeline, mock_components):
        # 1. Fail first interaction
        mock_components["recorder"].record.side_effect = RuntimeError("Transient device error")
        res1 = pipeline.run_interaction()
        assert res1.success is False
        assert pipeline.state == PipelineState.IDLE

        # 2. Succeed in next interaction
        mock_components["recorder"].record.side_effect = None
        res2 = pipeline.run_interaction()
        assert res2.success is True
        assert res2.state == PipelineState.COMPLETED
        assert pipeline.state == PipelineState.IDLE

    def test_pipeline_shutdown(self, pipeline, mock_components):
        pipeline.shutdown()
        mock_components["player"].stop.assert_called_once()
        mock_components["tts"].shutdown.assert_called_once()
        assert pipeline.state == PipelineState.IDLE


class TestVoicePipelineProgressiveAndTextInteractions:
    """Tests Phase 8 text interactions and progressive milestone callbacks."""

    def test_run_text_interaction_success(self, pipeline, mock_components):
        user_text = "What is the capital of France?"
        assistant_received = []
        states_received = []

        def on_assistant(text):
            assistant_received.append(text)

        def on_state(state):
            states_received.append(state)

        result = pipeline.run_text_interaction(
            conversation_id="conv-text-123",
            text=user_text,
            on_assistant_text=on_assistant,
            state_callback=on_state,
        )

        assert result.success is True
        assert result.conversation_id == "conv-text-123"
        assert result.user_text == user_text
        assert "Machine learning is a field" in result.assistant_text
        assert assistant_received == [result.assistant_text]

        # Verify state transitions: THINKING -> GENERATING_SPEECH -> PLAYING -> IDLE
        assert PipelineState.THINKING in states_received
        assert PipelineState.GENERATING_SPEECH in states_received
        assert PipelineState.PLAYING in states_received
        assert PipelineState.IDLE in states_received

        # Verify STT was not invoked, but LLM, TTS and AudioPlayer were
        mock_components["recorder"].record.assert_not_called()
        mock_components["stt"].transcribe.assert_not_called()
        mock_components["conv_manager"].process_message.assert_called_once()
        mock_components["tts"].generate.assert_called_once()
        mock_components["player"].play.assert_called_once()

    def test_run_text_interaction_empty_text_raises(self, pipeline):
        with pytest.raises(ValueError, match="empty or whitespace-only"):
            pipeline.run_text_interaction(text="   ")

    def test_run_interaction_progressive_callbacks(self, pipeline, mock_components):
        user_texts = []
        assistant_texts = []
        states = []

        res = pipeline.run_interaction(
            on_user_text=lambda t: user_texts.append(t),
            on_assistant_text=lambda t: assistant_texts.append(t),
            state_callback=lambda s: states.append(s),
        )

        assert res.success is True
        assert len(user_texts) == 1
        assert "Hello NOVA" in user_texts[0]
        assert len(assistant_texts) == 1
        assert "Machine learning" in assistant_texts[0]
        assert PipelineState.RECORDING in states
        assert PipelineState.TRANSCRIBING in states
        assert PipelineState.THINKING in states
        assert PipelineState.GENERATING_SPEECH in states
        assert PipelineState.PLAYING in states
        assert PipelineState.IDLE in states

