from PySide6.QtWidgets import (
    QMainWindow,
    QWidget,
    QLabel,
    QVBoxLayout,
)
from PySide6.QtCore import Qt


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("NOVA - AI Companion")
        self.resize(800, 600)

        self.setup_ui()

    def setup_ui(self):
        central_widget = QWidget()
        layout = QVBoxLayout()

        title = QLabel("NOVA")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)

        subtitle = QLabel(
            "Your Personal AI Companion"
        )
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)

        status = QLabel("System ready")
        status.setAlignment(Qt.AlignmentFlag.AlignCenter)

        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addWidget(status)

        central_widget.setLayout(layout)
        self.setCentralWidget(central_widget)
