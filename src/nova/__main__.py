import sys
import logging

from PySide6.QtWidgets import QApplication

from nova.core.config import settings
from nova.core.logger import setup_logging
from nova.ui.main_window import MainWindow


def main():
    logger = setup_logging()

    logger.info("Starting %s", settings.app_name)

    app = QApplication(sys.argv)

    window = MainWindow()
    window.show()

    exit_code = app.exec()

    logger.info("NOVA shutting down")

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
