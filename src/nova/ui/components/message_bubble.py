"""
MessageBubble widget for displaying individual user and assistant chat messages.
"""

from typing import Optional
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)


class MessageBubble(QWidget):
    """Chat message bubble distinguishing user vs assistant with optional timestamp."""

    def __init__(
        self,
        role: str,
        text: str,
        timestamp: Optional[str] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.role = role.lower()
        self.text = text
        self.timestamp = timestamp

        self.setup_ui()

    def setup_ui(self) -> None:
        outer_layout = QHBoxLayout(self)
        outer_layout.setContentsMargins(0, 2, 0, 2)

        # Bubble frame
        bubble = QFrame()
        is_user = self.role == "user"
        bubble.setObjectName("UserBubble" if is_user else "AssistantBubble")

        bubble_layout = QVBoxLayout(bubble)
        bubble_layout.setContentsMargins(12, 8, 12, 8)
        bubble_layout.setSpacing(4)

        # Sender label
        self.sender_label = QLabel("You" if is_user else "NOVA")
        self.sender_label.setObjectName("MessageSender")
        bubble_layout.addWidget(self.sender_label)

        # Message text label
        self.text_label = QLabel(self.text)
        self.text_label.setObjectName("MessageText")
        self.text_label.setWordWrap(True)
        self.text_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        bubble_layout.addWidget(self.text_label)

        # Optional timestamp
        self.time_label: Optional[QLabel] = None
        if self.timestamp:
            self.time_label = QLabel(self.timestamp)
            self.time_label.setObjectName("MessageTime")
            self.time_label.setAlignment(
                Qt.AlignmentFlag.AlignRight if is_user else Qt.AlignmentFlag.AlignLeft
            )
            bubble_layout.addWidget(self.time_label)

        # Alignment: User bubbles right-aligned; Assistant bubbles left-aligned
        if is_user:
            outer_layout.addStretch()
            outer_layout.addWidget(bubble)
        else:
            outer_layout.addWidget(bubble)
            outer_layout.addStretch()
