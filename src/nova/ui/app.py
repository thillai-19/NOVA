"""
Application entrypoint for the NOVA Desktop Application.
"""

import sys
import os
import signal
import logging
from typing import Optional

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt

from nova.ui.main_window import MainWindow

logger = logging.getLogger(__name__)


def create_app(
    argv: Optional[list[str]] = None,
    start_worker_thread: bool = True,
) -> tuple[QApplication, MainWindow]:
    """
    Initializes and configures the QApplication and MainWindow.
    """
    if argv is None:
        argv = sys.argv

    # Ensure clean font and platform rendering
    app = QApplication.instance()
    if app is None:
        app = QApplication(argv)

    app.setApplicationName("NOVA")
    app.setApplicationDisplayName("NOVA - AI Companion")

    window = MainWindow(start_worker_thread=start_worker_thread)
    return app, window


def main() -> int:
    """Main CLI entrypoint for launching the NOVA Desktop application."""
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Enable Ctrl+C to terminate the application from terminal
    signal.signal(signal.SIGINT, signal.SIG_DFL)

    app, window = create_app()
    window.show()

    logger.info("NOVA Desktop UI started.")
    ret = app.exec()
    logger.info(f"NOVA Desktop UI exited with code {ret}.")
    return ret


if __name__ == "__main__":
    sys.exit(main())
