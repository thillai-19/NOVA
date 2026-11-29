"""
StatusBar widget providing real-time pipeline status feedback.
"""

from typing import Optional
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QWidget,
)

from nova.core.pipeline import PipelineState


STATE_METADATA = {
    PipelineState.IDLE: ("● Ready", "#10b981"),
    PipelineState.RECORDING: ("● Listening to your voice...", "#ef4444"),
    PipelineState.TRANSCRIBING: ("● Transcribing speech with Whisper...", "#38bdf8"),
    PipelineState.THINKING: ("● NOVA is thinking...", "#a855f7"),
    PipelineState.GENERATING_SPEECH: ("● Generating speech with Qwen3-TTS...", "#6366f1"),
    PipelineState.PLAYING: ("● Speaking...", "#06b6d4"),
    PipelineState.COMPLETED: ("● Ready", "#10b981"),
    PipelineState.FAILED: ("● System Error", "#f43f5e"),
}


class StatusBar(QFrame):
    """Status bar displaying reactive pipeline state and feedback."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName("StatusBar")

        self.setup_ui()

    def setup_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 4, 16, 6)
        layout.setSpacing(10)

        self.state_badge = QLabel("● Ready")
        self.state_badge.setObjectName("StatusBadge")
        self.state_badge.setStyleSheet("color: #10b981; font-weight: 600;")
        layout.addWidget(self.state_badge)

        self.detail_label = QLabel("")
        self.detail_label.setObjectName("StatusDetail")
        self.detail_label.setStyleSheet("color: #94a3b8; font-size: 12px;")
        layout.addWidget(self.detail_label)

        layout.addStretch()

    @property
    def status_label(self) -> QLabel:
        """Backward compatible alias."""
        return self.state_badge

    def set_state(self, state: str | PipelineState, detail: Optional[str] = None) -> None:
        """Updates the status indicator based on actual PipelineState."""
        if isinstance(state, str):
            try:
                state_enum = PipelineState(state)
            except ValueError:
                state_enum = PipelineState.IDLE
        else:
            state_enum = state

        text, color = STATE_METADATA.get(state_enum, ("● Ready", "#94a3b8"))
        self.state_badge.setText(text)
        self.state_badge.setStyleSheet(f"color: {color}; font-weight: 600;")

        if detail:
            self.detail_label.setText(detail)
            self.detail_label.show()
        else:
            self.detail_label.setText("")
            self.detail_label.hide()
