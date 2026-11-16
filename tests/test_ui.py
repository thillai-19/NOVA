import os
from PySide6.QtWidgets import QApplication
from nova.ui.main_window import MainWindow

os.environ["QT_QPA_PLATFORM"] = "offscreen"

def test_main_window_creation():
    app = QApplication.instance()

    if app is None:
        app = QApplication([])

    window = MainWindow()

    assert window.windowTitle() == "NOVA - AI Companion"
    assert window.centralWidget() is not None

    window.close()
