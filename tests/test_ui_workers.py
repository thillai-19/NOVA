"""
Unit tests for PipelineWorker QObject threading, signals, and backend orchestration (Phase 8).
Uses PySide6 and mock pipeline components.
"""

import os
from pathlib import Path
from unittest.mock import MagicMock
import pytest
from PySide6.QtCore import QCoreApplication

from nova.core.pipeline import PipelineState, InteractionResult
from nova.ui.worker import PipelineWorker

os.environ["QT_QPA_PLATFORM"] = "offscreen"


@pytest.fixture(scope="session")
def qapp():
    app = QCoreApplication.instance()
    if app is None:
        app = QCoreApplication([])
    return app


@pytest.fixture
def mock_pipeline():
    p = MagicMock()
    p.state = PipelineState.IDLE
    p.tts = MagicMock()
    p.player = MagicMock()
    p.conversation_manager = MagicMock()
    return p


@pytest.fixture
def mock_repository():
    repo = MagicMock()
    repo.get_messages.return_value = [
        {"role": "user", "content": "What is Python?", "created_at": "2026-11-29 10:00:00"},
        {"role": "assistant", "content": "Python is a language.", "created_at": "2026-11-29 10:00:02"},
    ]
    repo.list_conversations.return_value = [
        {"conversation_id": "conv-1", "title": "Session 1"},
        {"conversation_id": "conv-2", "title": "Session 2"},
    ]
    return repo


def test_worker_initialization(qapp, mock_pipeline, mock_repository):
    """Verifies that initialize_backend prepares pipeline and emits ready signal."""
    worker = PipelineWorker(pipeline=mock_pipeline, repository=mock_repository)

    ready_emitted = []
    state_emitted = []
    worker.sig_ready.connect(lambda: ready_emitted.append(True))
    worker.sig_state_changed.connect(lambda s: state_emitted.append(s))

    worker.initialize_backend()

    assert len(ready_emitted) == 1
    assert state_emitted == [PipelineState.IDLE.value]
    mock_pipeline.tts.initialize.assert_called_once()


def test_worker_voice_interaction(qapp, mock_pipeline, mock_repository):
    """Verifies progressive signals during voice interaction."""
    # Configure mock pipeline run_interaction to invoke callbacks and return result
    def fake_run_interaction(conversation_id, record_duration, input_audio_path, on_user_text, on_assistant_text, state_callback):
        state_callback(PipelineState.RECORDING)
        state_callback(PipelineState.TRANSCRIBING)
        on_user_text("Spoken query from mic")
        state_callback(PipelineState.THINKING)
        on_assistant_text("Assistant spoken response")
        state_callback(PipelineState.GENERATING_SPEECH)
        state_callback(PipelineState.PLAYING)
        state_callback(PipelineState.COMPLETED)
        return InteractionResult(
            success=True,
            conversation_id="conv-voice-001",
            state=PipelineState.COMPLETED,
            user_text="Spoken query from mic",
            assistant_text="Assistant spoken response",
        )

    mock_pipeline.run_interaction.side_effect = fake_run_interaction

    worker = PipelineWorker(pipeline=mock_pipeline, repository=mock_repository)

    states = []
    user_texts = []
    assistant_texts = []
    finished_results = []

    worker.sig_state_changed.connect(lambda s: states.append(s))
    worker.sig_user_text_ready.connect(lambda t: user_texts.append(t))
    worker.sig_assistant_text_ready.connect(lambda t: assistant_texts.append(t))
    worker.sig_interaction_finished.connect(lambda r: finished_results.append(r))

    worker.start_voice_interaction(conversation_id="conv-voice-001", record_duration=5.0)

    assert user_texts == ["Spoken query from mic"]
    assert assistant_texts == ["Assistant spoken response"]
    assert len(finished_results) == 1
    assert finished_results[0].conversation_id == "conv-voice-001"
    assert PipelineState.RECORDING.value in states
    assert PipelineState.TRANSCRIBING.value in states
    assert PipelineState.THINKING.value in states


def test_worker_start_stop_recording(qapp, mock_pipeline, mock_repository):
    """Verifies that start_recording and stop_recording properly trigger recorder and pipeline."""
    mock_pipeline.audio_dir = Path("/tmp")
    mock_pipeline.recorder = MagicMock()

    def fake_run_interaction(conversation_id, record_duration, input_audio_path, on_user_text, on_assistant_text, state_callback):
        return InteractionResult(
            success=True,
            conversation_id=conversation_id,
            state=PipelineState.COMPLETED,
            user_text="Recorded voice query",
            assistant_text="Recorded voice reply",
        )

    mock_pipeline.run_interaction.side_effect = fake_run_interaction
    worker = PipelineWorker(pipeline=mock_pipeline, repository=mock_repository)

    states = []
    finished_results = []
    worker.sig_state_changed.connect(lambda s: states.append(s))
    worker.sig_interaction_finished.connect(lambda r: finished_results.append(r))

    # 1. Start recording
    worker.start_recording(conversation_id="conv-toggle-123")
    mock_pipeline.recorder.start_recording.assert_called_once()
    assert PipelineState.RECORDING.value in states

    # 2. Stop recording
    worker.stop_recording()
    mock_pipeline.recorder.stop_recording.assert_called_once()
    assert len(finished_results) == 1
    assert finished_results[0].conversation_id == "conv-toggle-123"


def test_worker_text_interaction(qapp, mock_pipeline, mock_repository):
    """Verifies progressive signals during text interaction."""
    def fake_run_text_interaction(conversation_id, text, on_assistant_text, state_callback):
        state_callback(PipelineState.THINKING)
        on_assistant_text("Response to typed text")
        state_callback(PipelineState.GENERATING_SPEECH)
        state_callback(PipelineState.PLAYING)
        state_callback(PipelineState.COMPLETED)
        return InteractionResult(
            success=True,
            conversation_id="conv-text-002",
            state=PipelineState.COMPLETED,
            user_text=text,
            assistant_text="Response to typed text",
        )

    mock_pipeline.run_text_interaction.side_effect = fake_run_text_interaction

    worker = PipelineWorker(pipeline=mock_pipeline, repository=mock_repository)

    states = []
    assistant_texts = []
    finished_results = []

    worker.sig_state_changed.connect(lambda s: states.append(s))
    worker.sig_assistant_text_ready.connect(lambda t: assistant_texts.append(t))
    worker.sig_interaction_finished.connect(lambda r: finished_results.append(r))

    worker.start_text_interaction(conversation_id="conv-text-002", text="Hello via text")

    assert assistant_texts == ["Response to typed text"]
    assert len(finished_results) == 1
    assert finished_results[0].user_text == "Hello via text"
    assert PipelineState.THINKING.value in states


def test_worker_load_history(qapp, mock_pipeline, mock_repository):
    """Verifies history query and emission."""
    worker = PipelineWorker(pipeline=mock_pipeline, repository=mock_repository)

    history_payloads = []
    worker.sig_history_loaded.connect(lambda cid, msgs: history_payloads.append((cid, msgs)))

    worker.load_history("conv-1")

    mock_repository.get_messages.assert_called_once_with("conv-1")
    assert len(history_payloads) == 1
    assert history_payloads[0][0] == "conv-1"
    assert len(history_payloads[0][1]) == 2


def test_worker_list_conversations(qapp, mock_pipeline, mock_repository):
    """Verifies conversation list query and emission."""
    worker = PipelineWorker(pipeline=mock_pipeline, repository=mock_repository)

    conv_lists = []
    worker.sig_conversations_listed.connect(lambda lst: conv_lists.append(lst))

    worker.list_conversations()

    mock_repository.list_conversations.assert_called_once_with(limit=25)
    assert len(conv_lists) == 1
    assert len(conv_lists[0]) == 2
    assert conv_lists[0][0]["conversation_id"] == "conv-1"


def test_worker_delete_conversation(qapp, mock_pipeline, mock_repository):
    """Verifies that delete_conversation calls repository and refreshes conversation list."""
    worker = PipelineWorker(pipeline=mock_pipeline, repository=mock_repository)

    conv_lists = []
    worker.sig_conversations_listed.connect(lambda lst: conv_lists.append(lst))

    worker.delete_conversation("conv-1")

    mock_repository.delete_conversation.assert_called_once_with("conv-1")
    mock_repository.list_conversations.assert_called_once()
    assert len(conv_lists) == 1


def test_worker_interaction_error(qapp, mock_pipeline, mock_repository):
    """Verifies error signal emission on pipeline exception."""
    mock_pipeline.run_text_interaction.side_effect = RuntimeError("Ollama connection refused")

    worker = PipelineWorker(pipeline=mock_pipeline, repository=mock_repository)

    errors = []
    worker.sig_interaction_error.connect(lambda stage, msg: errors.append((stage, msg)))

    worker.start_text_interaction(conversation_id="conv-err", text="Cause error")

    assert len(errors) == 1
    assert errors[0][0] == "FAILED"
    assert "Ollama connection refused" in errors[0][1]


def test_worker_request_shutdown(qapp, mock_pipeline, mock_repository):
    """Verifies clean shutdown delegation and completion signal."""
    worker = PipelineWorker(pipeline=mock_pipeline, repository=mock_repository)

    shutdown_events = []
    worker.sig_shutdown_completed.connect(lambda: shutdown_events.append(True))

    worker.request_shutdown()

    mock_pipeline.shutdown.assert_called_once()
    assert len(shutdown_events) == 1


def test_worker_reset_database(qapp, mock_pipeline, mock_repository):
    """Verifies that reset_database calls repository.reset_all_data and emits sig_database_reset."""
    mock_repository.reset_all_data = MagicMock()
    mock_repository.list_conversations.return_value = []
    worker = PipelineWorker(pipeline=mock_pipeline, repository=mock_repository)

    reset_results = []
    worker.sig_database_reset.connect(lambda s: reset_results.append(s))

    worker.reset_database()

    mock_repository.reset_all_data.assert_called_once()
    assert reset_results == [True]


def test_worker_check_db_status(qapp, mock_pipeline, mock_repository):
    """Verifies check_db_status queries conversations and active user name."""
    mock_repository.list_conversations.return_value = [{"conversation_id": "c1"}]
    mock_repository.get_user_name = MagicMock(return_value="Thillai")
    worker = PipelineWorker(pipeline=mock_pipeline, repository=mock_repository)

    statuses = []
    worker.sig_db_status.connect(lambda has_data, name: statuses.append((has_data, name)))

    worker.check_db_status()

    assert statuses == [(True, "Thillai")]
