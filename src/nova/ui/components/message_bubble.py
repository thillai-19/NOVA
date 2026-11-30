"""
MessageBubble widget for displaying individual user and assistant chat messages.
Includes rich markdown formatting to render clean, readable text without raw syntax symbols.
"""

import re
import html
from typing import Optional
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)


def format_message_text(text: str, is_user: bool = False) -> str:
    """
    Transforms raw LLM response text or user input into clean, styled rich text:
    - Eliminates raw markdown syntax markers (###, **, ```).
    - Formats headers as distinct, sleek section titles.
    - Accentuates bold phrases for typographic hierarchy.
    - Formats bullet points and numbered items cleanly.
    - Sanitizes HTML to prevent rendering bugs.
    """
    if not text:
        return ""

    # 1. Protect multi-line code blocks
    code_blocks = []
    def _save_block(m):
        code_blocks.append(m.group(1))
        return f"___CODE_BLOCK_{len(code_blocks)-1}___"

    text = re.sub(r"```(?:\w+)?\n([\s\S]*?)```", _save_block, text)

    # 2. Escape HTML entities
    text = html.escape(text)

    # 3. Clean markdown headers (e.g., '### **Title**:' -> clean section header)
    header_color = "#93c5fd" if is_user else "#38bdf8"
    def _header_sub(m):
        header_text = m.group(2).strip()
        header_text = re.sub(r"^\*\*(.*?)\*\*([:\s]*)$", r"\1\2", header_text)
        return f'<div style="font-size: 15px; font-weight: 700; color: {header_color}; margin-top: 10px; margin-bottom: 4px;">{header_text}</div>'

    text = re.sub(r"^(#{1,6})\s+(.+)$", _header_sub, text, flags=re.MULTILINE)

    # 4. Bold text: **text** -> clean <b> tag
    bold_color = "#ffffff"
    text = re.sub(r"\*\*(.+?)\*\*", rf'<b style="color: {bold_color};">\1</b>', text)

    # 5. Italic text: *text* -> <i> tag
    text = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<i>\1</i>", text)

    # 6. Inline code
    text = re.sub(
        r"`([^`]+)`",
        r'<code style="background-color: rgba(255,255,255,0.1); padding: 1px 4px; border-radius: 3px; font-family: monospace;">\1</code>',
        text,
    )

    # 7. Bullet items: '- ' or '* ' -> styled bullet div
    text = re.sub(
        r"^\s*[-*]\s+(.+)$",
        r'<div style="margin-left: 8px;">&bull; \1</div>',
        text,
        flags=re.MULTILINE,
    )

    # 8. Restore protected code blocks
    for idx, cb in enumerate(code_blocks):
        escaped_cb = html.escape(cb)
        replacement = f'<pre style="background-color: #1e293b; padding: 8px; border-radius: 6px; font-family: monospace; color: #cbd5e1; margin: 6px 0;"><code>{escaped_cb}</code></pre>'
        text = text.replace(f"___CODE_BLOCK_{idx}___", replacement)

    # 9. Clean up newlines around block elements
    text = text.replace("\n", "<br>")
    text = re.sub(r"(</div>)<br>", r"\1", text)
    text = re.sub(r"<br>(<div)", r"\1", text)
    text = re.sub(r"(</pre>)<br>", r"\1", text)
    text = re.sub(r"<br>(<pre)", r"\1", text)

    return f'<div style="line-height: 1.45;">{text}</div>'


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

        # Message text label with rich text formatting
        formatted_content = format_message_text(self.text, is_user=is_user)
        self.text_label = QLabel(formatted_content)
        self.text_label.setObjectName("MessageText")
        self.text_label.setTextFormat(Qt.TextFormat.RichText)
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
