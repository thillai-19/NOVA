"""
ChatView container widget managing the scrollable conversation area.
"""

from typing import Any, Optional
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .message_bubble import MessageBubble


class ChatView(QScrollArea):
    """Scrollable conversation container displaying MessageBubble widgets."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName("ChatScrollArea")
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        self._container = QWidget()
        self._container.setObjectName("ChatContainer")
        self._layout = QVBoxLayout(self._container)
        self._layout.setContentsMargins(16, 16, 16, 16)
        self._layout.setSpacing(10)

        self.empty_label = QLabel("Say something or click the microphone to talk to NOVA...")
        self.empty_label.setObjectName("EmptyChatPlaceholder")
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setStyleSheet("color: #64748b; font-size: 14px; padding: 40px;")
        self._layout.addWidget(self.empty_label)

        self._layout.addStretch()

        self.setWidget(self._container)

    def count(self) -> int:
        """Returns number of message bubbles currently displayed."""
        c = 0
        for i in range(self._layout.count()):
            item = self._layout.itemAt(i)
            if item and isinstance(item.widget(), MessageBubble):
                c += 1
        return c

    @property
    def messages(self) -> list[MessageBubble]:
        """Returns list of MessageBubble widgets currently in the chat."""
        res = []
        for i in range(self._layout.count()):
            item = self._layout.itemAt(i)
            if item and isinstance(item.widget(), MessageBubble):
                res.append(item.widget())
        return res

    def add_message(self, role: str, text: str, timestamp: Optional[str] = None) -> MessageBubble:
        """Appends a message bubble based on role ('user' or 'assistant')."""
        if role.lower() == "user":
            return self.add_user_message(text, timestamp)
        return self.add_assistant_message(text, timestamp)

    def clear(self) -> None:
        """Alias for clear_messages."""
        self.clear_messages()

    def add_user_message(self, text: str, timestamp: Optional[str] = None) -> MessageBubble:
        """Appends a new user message bubble and scrolls to bottom."""
        self.empty_label.hide()
        bubble = MessageBubble(role="user", text=text, timestamp=timestamp)
        # Insert before bottom stretch
        self._layout.insertWidget(self._layout.count() - 1, bubble)
        self.scroll_to_bottom()
        return bubble

    def add_assistant_message(self, text: str, timestamp: Optional[str] = None) -> MessageBubble:
        """Appends a new assistant message bubble and scrolls to bottom."""
        self.empty_label.hide()
        bubble = MessageBubble(role="assistant", text=text, timestamp=timestamp)
        self._layout.insertWidget(self._layout.count() - 1, bubble)
        self.scroll_to_bottom()
        return bubble

    def clear_messages(self) -> None:
        """Clears all conversation bubbles from the view."""
        for msg in self.messages:
            self._layout.removeWidget(msg)
            msg.deleteLater()
        self.empty_label.show()

    def load_messages(self, messages: list[dict[str, Any]]) -> None:
        """Loads and renders a list of message dicts from the repository."""
        self.clear_messages()
        for msg in messages:
            role = msg.get("role", "assistant")
            content = msg.get("content", "")
            time_str = msg.get("created_at")
            if time_str and len(str(time_str)) > 19:
                time_str = str(time_str)[:19].replace("T", " ")

            if role == "user":
                self.add_user_message(content, timestamp=time_str)
            elif role == "assistant":
                self.add_assistant_message(content, timestamp=time_str)

        self.scroll_to_bottom()

    def set_placeholder_text(self, text: str) -> None:
        """Sets the placeholder or welcome greeting displayed when chat is empty."""
        self.empty_label.setText(text)

    def scroll_to_bottom(self) -> None:
        """Smoothly scrolls the view to the latest message."""
        QTimer.singleShot(50, self._do_scroll_bottom)

    def _do_scroll_bottom(self) -> None:
        v_bar = self.verticalScrollBar()
        if v_bar:
            v_bar.setValue(v_bar.maximum())
