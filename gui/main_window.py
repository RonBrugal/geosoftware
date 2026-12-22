"""Main application window: a left nav list selecting a calculator panel.

Holds shared state (`borings_data`) that boring-dependent panels (settlement,
liquefaction) will read once the SPT entry panel is added in a later phase.
"""
from gui.qt import QtWidgets

from gui.panels.bearing_panel import BearingPanel
from gui.panels.consolidation_panel import ConsolidationPanel
from gui.panels.footing_settlement_panel import FootingSettlementPanel
from gui.panels.lateral_panel import LateralPanel
from gui.panels.wall_panel import WallPanel
from gui.panels.liquefaction_panel import LiquefactionPanel
from gui.panels.logspiral_panel import LogSpiralPanel
from gui.panels.settlement_panel import SettlementPanel
from gui.panels.slope_panel import SlopePanel
from gui.panels.lateral_pile_panel import LateralPilePanel
from gui.panels.pile_capacity_panel import PileCapacityPanel
from gui.panels.spt_panel import SPTPanel
from gui.panels.tieback_panel import TiebackPanel


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Geotechnical Calculator")
        self.resize(1200, 760)

        # Shared subsurface state, same dict shape the CLI builds (SPT/N60/...).
        # Boring-dependent panels read this; the SPT panel will populate it.
        self.borings_data = {}

        # Registry of (nav label, panel factory). Add panels here as they land.
        panel_specs = [
            ("Subsurface (SPT)", SPTPanel),
            ("Bearing Capacity", BearingPanel),
            ("Lateral Earth Pressure", LateralPanel),
            ("Log-Spiral Passive Pressure", LogSpiralPanel),
            ("Retaining Wall Stability", WallPanel),
            ("Slope Stability", SlopePanel),
            ("Settlement (Mat)", SettlementPanel),
            ("Settlement (Footing/Sand)", FootingSettlementPanel),
            ("Consolidation (Clay)", ConsolidationPanel),
            ("Liquefaction", LiquefactionPanel),
            ("Tieback Anchor", TiebackPanel),
            ("Pile Capacity", PileCapacityPanel),
            ("Lateral Pile (p-y)", LateralPilePanel),
        ]

        self.nav = QtWidgets.QListWidget()
        self.nav.setMaximumWidth(260)
        self.stack = QtWidgets.QStackedWidget()

        for label, factory in panel_specs:
            self.nav.addItem(label)
            self.stack.addWidget(factory(window=self))

        self.nav.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.nav.setCurrentRow(0)

        central = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(central)
        layout.addWidget(self.nav)
        layout.addWidget(self.stack, stretch=1)
        self.setCentralWidget(central)
