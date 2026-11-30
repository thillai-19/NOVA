"""
Comprehensive automated tests for NOVA Desktop UI components and MainWindow (Phase 8).
Executes offscreen without opening physical windows.
"""

import os
import sys
import pytest
from unittest.mock import MagicMock
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt

from nova.core.pipeline import PipelineState, InteractionResult
from nova.ui.components.message_bubble import MessageBubble
from nova.ui.components.chat_view import ChatView
from nova.ui.components.input_bar import InputBar
from nova.ui.components.status_bar import StatusBar
from nova.ui.main_window import MainWindow
from nova.ui.app import create_app

os.environ["QT_QPA_PLATFORM"] = "offscreen"


@pytest.fixture(scope="session")
def qapp():
    """Shared QApplication fixture for offscreen tests."""
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_main_window_creation(qapp):
    """Verifies MainWindow creation and compliance with original test constraints."""
    window = MainWindow(start_worker_thread=False)

    assert window.windowTitle() == "NOVA - AI Companion"
    assert window.centralWidget() is not None
    assert window.chat_view is not None
    assert window.input_bar is not None
    assert window.status_bar is not None
    assert window.session_selector is not None
    assert window.new_chat_btn is not None
    assert window.delete_chat_btn is not None

    window.close()


def test_message_bubble(qapp):
    """Verifies MessageBubble creation, role styling, and content."""
    # User message
    user_bubble = MessageBubble(role="user", text="Hello NOVA", timestamp="10:00 AM")
    assert user_bubble.role == "user"
    assert "Hello NOVA" in user_bubble.text_label.text()
    assert "10:00 AM" in user_bubble.time_label.text()

    # Assistant message
    asst_bubble = MessageBubble(role="assistant", text="Hello! How can I help you?", timestamp="10:01 AM")
    assert asst_bubble.role == "assistant"
    assert "Hello! How can I help you?" in asst_bubble.text_label.text()


def test_message_bubble_markdown_formatting(qapp):
    """Verifies that raw LLM markdown symbols like '###' and '**' are cleaned and formatted."""
    raw_markdown = (
        "### **AI Examples (Broader Scope)**\n"
        "1. **Virtual Assistants**: Use **NLP**.\n"
        "### **Key Difference**:\n"
        "- **AI** is broad.\n"
        "- **ML** is a subset."
    )
    bubble = MessageBubble(role="assistant", text=raw_markdown)
    rendered = bubble.text_label.text()

    # Raw markers must be stripped
    assert "###" not in rendered
    assert "**" not in rendered

    # Rich formatted tags must be present
    assert "AI Examples (Broader Scope)" in rendered
    assert "Key Difference:" in rendered
    assert "&bull;" in rendered
    assert "Virtual Assistants" in rendered


def test_toggle_mic_recording(qapp):
    """Verifies push-to-start / push-to-stop microphone toggle behavior in MainWindow."""
    window = MainWindow(start_worker_thread=False)

    start_calls = []
    stop_calls = []
    window._sig_start_recording.connect(lambda cid: start_calls.append(cid))
    window._sig_stop_recording.connect(lambda: stop_calls.append(True))

    # Click 1: Start recording
    assert window._is_recording is False
    window.input_bar.mic_btn.click()
    assert window._is_recording is True
    assert len(start_calls) == 1
    assert len(stop_calls) == 0
    assert window.input_bar.mic_btn.text() == "⏹ Stop"
    assert window.input_bar.mic_btn.isEnabled() is True  # Must stay enabled so user can stop!

    # Click 2: Stop recording
    window.input_bar.mic_btn.click()
    assert window._is_recording is False
    assert len(start_calls) == 1
    assert len(stop_calls) == 1
    assert window.input_bar.mic_btn.text() == "⏳ Processing..."
    assert window.input_bar.mic_btn.isEnabled() is False

    window.close()


def test_chat_view(qapp):
    """Verifies ChatView message addition, batch loading, and clearing."""
    chat = ChatView()

    # Initially empty with placeholder
    assert chat.count() == 0
    assert not chat.empty_label.isHidden()

    # Add single message
    bubble = chat.add_message("user", "Testing single message", "10:05 AM")
    assert chat.count() == 1
    assert chat.empty_label.isHidden()
    assert bubble.role == "user"

    # Add assistant response
    chat.add_message("assistant", "Testing assistant response", "10:06 AM")
    assert chat.count() == 2

    # Clear chat
    chat.clear()
    assert chat.count() == 0
    assert not chat.empty_label.isHidden()

    # Load messages in batch
    messages = [
        {"role": "user", "content": "Query 1", "created_at": "2026-11-29 10:10:00"},
        {"role": "assistant", "content": "Answer 1", "created_at": "2026-11-29 10:10:02"},
        {"role": "user", "content": "Query 2", "created_at": "2026-11-29 10:11:00"},
    ]
    chat.load_messages(messages)
    assert chat.count() == 3
    assert chat.empty_label.isHidden()


def test_input_bar_interactions(qapp):
    """Verifies text entry, send button, record button, and busy states."""
    input_bar = InputBar()

    send_signals = []
    record_signals = []
    input_bar.send_requested.connect(lambda txt: send_signals.append(txt))
    input_bar.record_requested.connect(lambda: record_signals.append(True))

    # Empty text shouldn't emit send
    input_bar.text_input.setText("")
    input_bar.send_btn.click()
    assert len(send_signals) == 0

    # Non-empty text emits send and clears input field
    input_bar.text_input.setText("Tell me a joke")
    input_bar.send_btn.click()
    assert send_signals == ["Tell me a joke"]
    assert input_bar.text_input.text() == ""

    # Enter key triggers send
    input_bar.text_input.setText("What is NOVA?")
    input_bar.text_input.returnPressed.emit()
    assert send_signals == ["Tell me a joke", "What is NOVA?"]
    assert input_bar.text_input.text() == ""

    # Mic button emits record_requested
    input_bar.mic_btn.click()
    assert len(record_signals) == 1

    # Busy state disables text input and send button
    input_bar.set_busy(True, recording=True)
    assert not input_bar.text_input.isEnabled()
    assert not input_bar.send_btn.isEnabled()
    assert input_bar.mic_btn.property("recording") is True

    # Idle state reenables
    input_bar.set_busy(False)
    assert input_bar.text_input.isEnabled()
    assert input_bar.send_btn.isEnabled()
    assert input_bar.mic_btn.property("recording") is False


def test_status_bar_transitions(qapp):
    """Verifies StatusBar displays correct label and badge for each PipelineState."""
    status_bar = StatusBar()

    # IDLE
    status_bar.set_state(PipelineState.IDLE)
    assert "Ready" in status_bar.state_badge.text()

    # RECORDING
    status_bar.set_state(PipelineState.RECORDING, "Listening to microphone...")
    assert "Listening" in status_bar.state_badge.text()
    assert "Listening to microphone..." in status_bar.detail_label.text()

    # TRANSCRIBING
    status_bar.set_state(PipelineState.TRANSCRIBING)
    assert "Transcribing" in status_bar.state_badge.text()

    # THINKING
    status_bar.set_state(PipelineState.THINKING)
    assert "thinking" in status_bar.state_badge.text().lower()

    # GENERATING_SPEECH (shows thinking until TTS audio playback is ready)
    status_bar.set_state(PipelineState.GENERATING_SPEECH)
    assert "thinking" in status_bar.state_badge.text().lower()

    # PLAYING
    status_bar.set_state(PipelineState.PLAYING)
    assert "speaking" in status_bar.state_badge.text().lower()

    # COMPLETED
    status_bar.set_state(PipelineState.COMPLETED)
    assert "ready" in status_bar.state_badge.text().lower()

    # FAILED
    status_bar.set_state(PipelineState.FAILED, "Whisper model not found")
    assert "error" in status_bar.state_badge.text().lower()
    assert "Whisper model not found" in status_bar.detail_label.text()


def test_main_window_progressive_events(qapp):
    """Verifies MainWindow updates chat view and status on worker signals."""
    window = MainWindow(start_worker_thread=False)

    # 1. User sends text
    window.input_bar.text_input.setText("Hello NOVA!")
    window._on_send_text("Hello NOVA!")
    assert window.chat_view.count() == 1
    assert window.input_bar.send_btn.isEnabled() is False

    # 2. Assistant text arrives progressively
    window._on_assistant_text("Hello! I am NOVA, your assistant.")
    assert window.chat_view.count() == 2
    last_bubble = window.chat_view.messages[-1]
    assert last_bubble.role == "assistant"
    assert "Hello! I am NOVA" in last_bubble.text_label.text()

    # 3. Interaction finishes
    mock_res = InteractionResult(
        success=True,
        conversation_id="conv-123",
        state=PipelineState.COMPLETED,
        user_text="Hello NOVA!",
        assistant_text="Hello! I am NOVA, your assistant.",
    )
    window._on_interaction_finished(mock_res)
    assert window.input_bar.text_input.isEnabled() is True
    assert "ready" in window.status_bar.state_badge.text().lower()

    # 4. User starts new chat
    window._on_new_chat()
    assert window.current_conversation_id is None
    assert window.chat_view.count() == 0

    window.close()


def test_create_app(qapp):
    """Verifies create_app initializes QApplication and MainWindow."""
    app, win = create_app(start_worker_thread=False)
    assert app is not None
    assert win is not None
    assert win.windowTitle() == "NOVA - AI Companion"
    win.close()
