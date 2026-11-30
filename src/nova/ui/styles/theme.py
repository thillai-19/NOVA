"""
Theme and styles for NOVA PySide6 Desktop Application.
Modern dark color palette and clean QSS stylesheet.
"""

DARK_THEME_QSS = """
/* Global Window & Typography */
QMainWindow, QWidget#CentralWidget {
    background-color: #0f172a; /* Slate 900 */
    color: #f8fafc; /* Slate 50 */
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: 13px;
}

/* Header Bar */
QFrame#HeaderBar {
    background-color: #1e293b; /* Slate 800 */
    border-bottom: 1px solid #334155; /* Slate 700 */
    padding: 8px 16px;
}

QLabel#AppTitle {
    font-size: 17px;
    font-weight: 700;
    color: #38bdf8; /* Sky 400 */
}

QLabel#AppSubtitle {
    font-size: 12px;
    color: #94a3b8; /* Slate 400 */
}

/* Header Buttons & Combo Box */
QPushButton#HeaderButton {
    background-color: #0284c7;
    color: #ffffff;
    border: 1px solid #0369a1;
    border-radius: 6px;
    padding: 6px 14px;
    font-weight: 600;
}

QPushButton#HeaderButton:hover {
    background-color: #0369a1;
    border-color: #38bdf8;
}

QPushButton#HeaderButton:pressed {
    background-color: #075985;
}

QPushButton#HeaderDeleteButton {
    background-color: #1e293b;
    color: #f87171;
    border: 1px solid #7f1d1d;
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 500;
}

QPushButton#HeaderDeleteButton:hover {
    background-color: #7f1d1d;
    color: #fef2f2;
    border-color: #ef4444;
}

QPushButton#HeaderDeleteButton:pressed {
    background-color: #450a0a;
}

QPushButton#HeaderResetButton {
    background-color: #1e293b;
    color: #fbbf24;
    border: 1px solid #78350f;
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 500;
}

QPushButton#HeaderResetButton:hover {
    background-color: #78350f;
    color: #fef3c7;
    border-color: #f59e0b;
}

QPushButton#HeaderResetButton:pressed {
    background-color: #451a03;
}

QComboBox#SessionSelector {
    background-color: #1e293b;
    color: #f8fafc;
    border: 1px solid #475569;
    border-radius: 6px;
    padding: 5px 10px;
    min-width: 180px;
}

QComboBox#SessionSelector::drop-down {
    border: none;
    padding-right: 8px;
}

QComboBox QAbstractItemView {
    background-color: #1e293b;
    color: #f8fafc;
    selection-background-color: #2563eb;
    border: 1px solid #475569;
    outline: none;
}

/* Chat Scroll Area */
QScrollArea#ChatScrollArea {
    background-color: #0f172a;
    border: none;
}

QWidget#ChatContainer {
    background-color: #0f172a;
}

/* ScrollBars */
QScrollBar:vertical {
    border: none;
    background: #0f172a;
    width: 8px;
    margin: 0px 0px 0px 0px;
}

QScrollBar::handle:vertical {
    background: #334155;
    min-height: 20px;
    border-radius: 4px;
}

QScrollBar::handle:vertical:hover {
    background: #475569;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}

/* Message Bubbles */
QFrame#UserBubble {
    background-color: #2563eb; /* Blue 600 */
    border-radius: 12px;
    padding: 10px 14px;
    margin: 4px 12px 4px 60px;
}

QFrame#AssistantBubble {
    background-color: #1e293b; /* Slate 800 */
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 10px 14px;
    margin: 4px 60px 4px 12px;
}

QLabel#MessageSender {
    font-size: 11px;
    font-weight: 600;
    color: #cbd5e1;
    margin-bottom: 3px;
}

QLabel#MessageText {
    font-size: 13px;
    line-height: 1.4;
    color: #f8fafc;
}

QLabel#MessageTime {
    font-size: 10px;
    color: #94a3b8;
    margin-top: 4px;
}

/* Input Bar & Controls */
QFrame#InputBar {
    background-color: #1e293b;
    border-top: 1px solid #334155;
    padding: 12px 16px;
}

QLineEdit#TextInput {
    background-color: #0f172a;
    color: #f8fafc;
    border: 1px solid #475569;
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 13px;
}

QLineEdit#TextInput:focus {
    border: 1px solid #38bdf8;
}

QLineEdit#TextInput:disabled {
    background-color: #1e293b;
    color: #64748b;
    border-color: #334155;
}

QPushButton#SendButton {
    background-color: #2563eb;
    color: #ffffff;
    border: none;
    border-radius: 8px;
    padding: 10px 18px;
    font-weight: 600;
}

QPushButton#SendButton:hover {
    background-color: #1d4ed8;
}

QPushButton#SendButton:pressed {
    background-color: #1e40af;
}

QPushButton#SendButton:disabled {
    background-color: #334155;
    color: #64748b;
}

QPushButton#MicButton {
    background-color: #334155;
    color: #f8fafc;
    border: 1px solid #475569;
    border-radius: 8px;
    padding: 10px 16px;
    font-weight: 600;
}

QPushButton#MicButton:hover {
    background-color: #475569;
    border-color: #64748b;
}

QPushButton#MicButton:disabled {
    background-color: #1e293b;
    color: #64748b;
    border-color: #334155;
}

QPushButton#MicButton[recording="true"] {
    background-color: #dc2626; /* Red 600 */
    border-color: #ef4444;
    color: #ffffff;
}

/* Status Bar */
QFrame#StatusBar {
    background-color: #0f172a;
    border-top: 1px solid #1e293b;
    padding: 4px 16px;
}

QLabel#StatusBadge {
    font-size: 11px;
    font-weight: 500;
    color: #94a3b8;
}
"""
