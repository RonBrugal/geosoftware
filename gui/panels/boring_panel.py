"""Base for panels that consume the shared borings_data built by the SPT panel.

Adds a boring selector above the form and refreshes it from
window.borings_data each time the panel is shown, so borings created in the SPT
panel appear here without restarting the app.
"""

from gui.panels.base_panel import BasePanel
from gui.qt import QtWidgets


class BoringPanel(BasePanel):
    def extra_left_widgets(self):
        box = QtWidgets.QGroupBox("Boring")
        v = QtWidgets.QVBoxLayout(box)
        self.boring_combo = QtWidgets.QComboBox()
        self.boring_combo.setToolTip(
            "Choose a valid SPT profile from Subsurface for this analysis."
        )
        v.addWidget(self.boring_combo)
        self._hint = QtWidgets.QLabel("")
        self._hint.setObjectName("small")
        self._hint.setWordWrap(True)
        v.addWidget(self._hint)
        return [box]

    def showEvent(self, event):
        self._refresh_borings()
        super().showEvent(event)

    def _refresh_borings(self):
        data = getattr(self.window_ref, "borings_data", {}) or {}
        current = self.boring_combo.currentText()
        self.boring_combo.blockSignals(True)
        self.boring_combo.clear()
        self.boring_combo.addItems(list(data.keys()))
        if current:  # preserve selection across refreshes
            idx = self.boring_combo.findText(current)
            if idx >= 0:
                self.boring_combo.setCurrentIndex(idx)
        self.boring_combo.blockSignals(False)
        if not data:
            self._hint.setText(
                "No borings yet — build a profile in the "
                "“Subsurface (SPT)” panel first."
            )
        else:
            self._hint.setText("")

    def current_boring(self):
        bid = self.boring_combo.currentText()
        return bid if bid else None

    def settlement_boring(self):
        """Return the selected boring ID after checking the stiffness profile."""
        bid = self.current_boring()
        if bid is None:
            raise ValueError(
                "No boring selected. Build a profile in the "
                "Subsurface (SPT) panel first."
            )
        data = self.window_ref.borings_data.get(bid, {})
        if not data.get("n60_values") or not data.get("E"):
            raise ValueError(
                f"Boring '{bid}' has no N60/E profile. "
                "Click 'Build profile' in the SPT panel."
            )
        return bid
