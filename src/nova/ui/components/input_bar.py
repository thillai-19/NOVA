"""
InputBar widget managing text entry, Send action, and Microphone toggle.
"""

from typing import Optional
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QWidget,
)


class InputBar(QFrame):
    """Bottom input bar containing text input, Send button, and Microphone trigger."""

    sig_send_clicked = Signal(str)
    sig_mic_clicked = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName("InputBar")
        self._is_busy = False

        self.setup_ui()

    def setup_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 10, 16, 12)
        layout.setSpacing(10)

        # Text input
        self.text_input = QLineEdit()
        self.text_input.setObjectName("TextInput")
        self.text_input.setPlaceholderText("Type a message to NOVA or click the microphone...")
        self.text_input.returnPressed.connect(self._on_send)
        layout.addWidget(self.text_input, stretch=1)

        # Send button
        self.send_button = QPushButton("Send")
        self.send_button.setObjectName("SendButton")
        self.send_button.clicked.connect(self._on_send)
        layout.addWidget(self.send_button)

        # Microphone button
        self.mic_button = QPushButton("🎤 Speak")
        self.mic_button.setObjectName("MicButton")
        self.mic_button.clicked.connect(self.sig_mic_clicked.emit)
        layout.addWidget(self.mic_button)

    @property
    def send_requested(self):
        return self.sig_send_clicked

    @property
    def record_requested(self):
        return self.sig_mic_clicked

    @property
    def send_btn(self):
        return self.send_button

    @property
    def mic_btn(self):
        return self.mic_button

    def _on_send(self) -> None:
        text = self.text_input.text().strip()
        if text and not self._is_busy:
            self.text_input.clear()
            self.sig_send_clicked.emit(text)

    def set_busy(
        self,
        busy: bool,
        is_recording: bool = False,
        recording: Optional[bool] = None,
    ) -> None:
        """Enables or restricts input controls depending on interaction state."""
        if recording is not None:
            is_recording = recording

        self._is_busy = busy
        self.text_input.setEnabled(not busy)
        self.send_button.setEnabled(not busy)

        if busy and is_recording:
            self.mic_button.setProperty("recording", True)
            self.mic_button.setText("⏹ Listening...")
            self.mic_button.setEnabled(False)
        elif busy:
            self.mic_button.setProperty("recording", False)
            self.mic_button.setText("⏳ Processing...")
            self.mic_button.setEnabled(False)
        else:
            self.mic_button.setProperty("recording", False)
            self.mic_button.setText("🎤 Speak")
            self.mic_button.setEnabled(True)

        # Force style re-polish for dynamic properties
        self.mic_button.style().unpolish(self.mic_button)
        self.mic_button.style().polish(self.mic_button)
