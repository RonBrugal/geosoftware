"""Edit the current stage's embedded reinforcement in model coordinates."""

import math

from gui.hover_help import describe
from gui.qt import QtWidgets as W

COLUMNS = (
    ("Name", "A unique name for the reinforcement line."),
    (
        "Stations (ft)",
        "Ordered x, elevation pairs in feet. Separate stations with a vertical bar. Add intermediate stations for distributed load transfer.",
    ),
    ("EA", "Axial rigidity per foot of wall, in lb/ft."),
    ("T limit", "Maximum tensile force per foot of wall, in lb/ft."),
    ("Prestress", "Installed tension in lb/ft, up to the tensile limit."),
    (
        "Bond k",
        "Transfer force per foot of wall per foot of bar per foot of relative slip. Leave both bond entries empty for a fully bonded tie.",
    ),
    (
        "Bond limit",
        "Maximum transfer per foot of wall per foot of bar. Use both bond properties on straight bars only.",
    ),
)


class TieEditor(W.QWidget):
    def __init__(self, items):
        super().__init__()
        layout = W.QVBoxLayout(self)
        note = W.QLabel(
            "Enter stations from one end to the other, for example 2,5 | 7,5 | 12,5. Add stations along the embedded length. For interface slip, specify both bond properties on a straight bar. All forces are per foot of wall."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        self.table = t = W.QTableWidget(0, len(COLUMNS))
        t.setHorizontalHeaderLabels([k for k, _ in COLUMNS])
        for j, (_, tip) in enumerate(COLUMNS):
            t.horizontalHeaderItem(j).setToolTip(tip)
        t.setColumnWidth(1, 230)
        t.setAlternatingRowColors(True)
        layout.addWidget(t)
        actions = W.QHBoxLayout()
        for label, tip, fn in (
            (
                "Add bar",
                "Add an embedded reinforcement line to this stage.",
                lambda: self.add({}),
            ),
            (
                "Remove selected bar",
                "Remove the current line from this stage.",
                lambda: t.removeRow(t.currentRow()),
            ),
        ):
            button = W.QPushButton(label)
            describe(button, tip)
            button.clicked.connect(fn)
            actions.addWidget(button)
        layout.addLayout(actions)
        for item in items:
            self.add(item)

    def add(self, item):
        i = self.table.rowCount()
        self.table.insertRow(i)
        coords = " | ".join(f"{x}, {z}" for x, z in item.get("points", []))
        values = [
            item.get("name", ""),
            coords,
            item.get("EA", ""),
            item.get("capacity", ""),
            item.get("prestress", 0),
            item.get("bond_stiffness", ""),
            item.get("bond_strength", ""),
        ]
        for col, value in enumerate(values):
            cell = W.QTableWidgetItem(str(value))
            cell.setToolTip(COLUMNS[col][1])
            self.table.setItem(i, col, cell)
        self.table.setCurrentCell(i, 0)

    def lines(self):
        out = []
        for i in range(self.table.rowCount()):
            name, coords, ea, cap, pre, k, limit = (
                self.table.item(i, j).text().strip() for j in range(len(COLUMNS))
            )
            if not name or any(x["name"] == name for x in out):
                raise ValueError("Give each bar a unique name.")
            try:
                points = [
                    [float(x) for x in pair.split(",")] for pair in coords.split("|")
                ]
                if len(points) < 2 or any(len(pt) != 2 for pt in points):
                    raise ValueError
                item = {
                    "name": name,
                    "points": points,
                    "EA": float(ea),
                    "capacity": float(cap),
                    "prestress": float(pre),
                }
                if k or limit:
                    item.update(bond_stiffness=float(k), bond_strength=float(limit))
                if not all(math.isfinite(x) for pt in points for x in pt):
                    raise ValueError
            except ValueError as exc:
                raise ValueError(
                    f"Check stations and numerical properties for {name}. Specify both bond properties or leave both blank."
                ) from exc
            out.append(item)
        return out
