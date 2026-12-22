"""A matplotlib Figure embedded in a Qt widget, with the standard nav toolbar.

The toolbar gives pan / zoom / save for free, so even auto-generated diagrams
get CAD-like navigation without a custom canvas.
"""
import matplotlib

matplotlib.use("QtAgg")  # resolves to PyQt6 via the installed binding

from matplotlib.backends.backend_qtagg import (  # noqa: E402
    FigureCanvasQTAgg,
    NavigationToolbar2QT,
)
from matplotlib.figure import Figure  # noqa: E402

from gui.qt import QtWidgets  # noqa: E402


class PlotCanvas(QtWidgets.QWidget):
    """matplotlib canvas + toolbar.

    Typical use from a panel:
        ax = canvas.clear()
        plots.draw_something(ax, ...)
        canvas.refresh()
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.figure = Figure(figsize=(7, 5), layout="tight")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

    def clear(self):
        """Reset the figure and return a fresh Axes to draw on."""
        self.figure.clear()
        return self.figure.add_subplot(111)

    def refresh(self):
        """Repaint after drawing."""
        self.canvas.draw_idle()
