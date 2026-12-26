"""Entry point for the desktop GUI.

Run from the project root with either:
    python -m gui.app
    python gui/app.py

The sys.path insert makes the second form work too, so the top-level calculation
modules (lateral_earth_pressures, bearing_capacity, ...) import cleanly
regardless of how the app is launched.
"""
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from gui.qt import QtWidgets  # noqa: E402
from gui.main_window import MainWindow  # noqa: E402
from gui.theme import desktop_palette  # noqa: E402
from gui.hover_help import HoverStyle  # noqa: E402


def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle(HoverStyle())
    app.setApplicationName("geo freeware")
    app.setPalette(desktop_palette())
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
