"""Print and package a calculation review without changing the active model view."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from gui import cad
from gui.calculation_report import DEFAULTS, SECTIONS, build_report, summary
from gui.hover_help import describe
from gui.qt import Qt
from gui.qt import QtCore as C
from gui.qt import QtGui as G
from gui.qt import QtPrintSupport as P
from gui.qt import QtWidgets as W
from gui.report_data import IDENTITY, write_package
from gui.site_editor import button, caption, row


class ReportDialog(W.QDialog):
    def __init__(self, project, parent):
        super().__init__(parent)
        self.setWindowTitle("Calculation report  ·  geo freeware")
        screen = parent.screen().availableGeometry()
        self.resize(min(1170, screen.width() - 50), min(824, screen.height() - 75))
        self.project = dict(project)
        self.book = None
        self.current = cad.stage_index(project["site"])
        self.refresh = C.QTimer(self, singleShot=True, interval=450)
        self.refresh.timeout.connect(self.rebuild)
        self.controls = {}
        self.details = {}
        main = W.QVBoxLayout(self)
        top = W.QHBoxLayout()
        title = W.QLabel("Calculation review")
        title.setObjectName("sectionTitle")
        top.addWidget(title)
        top.addStretch()
        self.paper = W.QComboBox()
        self.paper.addItems(["US Letter", "A4"])
        describe(
            self.paper,
            "Paper size for the preview, printer and PDF. Pages use portrait orientation.",
        )
        self.paper.currentIndexChanged.connect(self.changed)
        top.addWidget(self.paper)
        self.print_btn = button(
            "Print…", self.print_report, "Choose a printer and page range."
        )
        self.package_btn = button(
            "Save package…",
            lambda: self.save(True),
            "ZIP includes the PDF, full project with all stages and selected stage result files.",
        )
        self.pdf_btn = button(
            "Save PDF…",
            lambda: self.save(False),
            "Save the selected report pages as a searchable PDF.",
        )
        self.pdf_btn.setObjectName("primary")
        for widget in (self.print_btn, self.package_btn, self.pdf_btn):
            top.addWidget(widget)
        main.addLayout(top)
        body = W.QHBoxLayout()
        main.addLayout(body, 1)
        tabs = W.QTabWidget()
        tabs.setFixedWidth(348)
        body.addWidget(tabs)
        contents = W.QWidget()
        form = W.QVBoxLayout(contents)
        form.addWidget(caption("CONSTRUCTION STAGES"))
        self.stages = W.QListWidget()
        self.stages.setObjectName("materials")
        self.stages.setMinimumHeight(72)
        describe(
            self.stages,
            "Check each stage to include. The count is the number of stored calculation records.",
        )
        for i, (stage, record) in enumerate(
            zip(project["site"]["stages"], project["results"])
        ):
            count = len(list(summary(record)))
            item = W.QListWidgetItem(
                f"{i + 1:02d}   {stage['name']}   ·   {count} results"
            )
            item.setCheckState(Qt.CheckState.Checked)
            item.setToolTip(
                "Include this stage in the report. "
                + ("Active stage." if i == self.current else "")
            )
            self.stages.addItem(item)
        self.stages.itemChanged.connect(self.changed)
        form.addWidget(self.stages, 1)
        form.addLayout(
            row(
                button(
                    "All stages",
                    lambda: self.select(True),
                    "Include every stage in construction order.",
                ),
                button(
                    "Current only",
                    lambda: self.select(False),
                    "Include only the active model stage.",
                ),
            )
        )
        form.addWidget(caption("PRINT SECTIONS"))
        tips = [
            "Draw the fitted model with stations, geometry, polygons, enabled objects, loads and boundary conditions.",
            "Include primary material parameters and field boring values.",
            "List all saved material parameters, including inactive defaults. This can add several pages.",
            "List stage solver options and available settings recorded by the panels.",
            "Include field extrema, their node or cell indices, and peak member actions.",
            "List stage histories, time traces and strength-reduction trials. Long records can add many pages.",
            "Include stored slope, solid and supplementary calculation output and warnings.",
            "Show key FEM field maps and stored panel figures in the enabled analysis sections.",
            "Generate maps of every stored 2D FEM field, including nodal and cell quantities. This can add many pages.",
            "Include critical 2D slice geometry and forces where captured. This also includes the slope panel.",
        ]
        for (key, name), tip in zip(SECTIONS.items(), tips, strict=True):
            box = W.QCheckBox(name)
            describe(box, tip)
            self.controls[key] = box
            box.setChecked(key in DEFAULTS)
            box.toggled.connect(self.changed)
            form.addWidget(box)
        msg = W.QLabel(
            "Summary pages are always included. The ZIP includes the full model, all stages and boring data, even when omitted from print."
        )
        msg.setWordWrap(True)
        msg.setObjectName("hint")
        form.addWidget(msg)

        def add_tab(widget, name):
            scroll = W.QScrollArea()
            scroll.setFrameShape(W.QFrame.Shape.NoFrame)
            scroll.setWidgetResizable(True)
            scroll.setWidget(widget)
            tabs.addTab(scroll, name)

        add_tab(contents, "Contents")
        identity = W.QWidget()
        form = W.QVBoxLayout(identity)
        for key, label in IDENTITY.items():
            form.addWidget(caption(label))
            v = project.get("report", {}).get(key, "")
            if key == "notes":
                field = W.QPlainTextEdit()
                field.setPlainText(v)
                field.setPlaceholderText(
                    "Purpose, load cases, acceptance criteria and assumptions"
                )
            else:
                field = W.QLineEdit(v)
                field.setMaxLength(120)
            describe(
                field,
                f"{label} for the cover sheet. Saved with the project when you save the model.",
            )
            self.details[key] = field
            field.textChanged.connect(self.changed)
            form.addWidget(field)
        form.addWidget(
            button(
                "Keep project details",
                self.remember,
                "Keep these entries in the model for your next save.",
            )
        )
        msg = W.QLabel(
            "Printing or saving a report also keeps these details in the model. Save the project to retain them on disk."
        )
        msg.setObjectName("small")
        msg.setWordWrap(True)
        form.addWidget(msg)
        add_tab(identity, "Project details")

        view = W.QVBoxLayout()
        body.addLayout(view, 1)
        self.page = W.QComboBox()
        self.page.setMinimumWidth(100)
        self.page.setSizeAdjustPolicy(
            W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.page.currentIndexChanged.connect(self.preview)
        describe(self.page, "Jump to a report page by its number and heading.")
        self.zoom = W.QComboBox()
        self.zoom.addItems(["Fit page", "Fit width", "100%", "150%"])
        self.zoom.currentIndexChanged.connect(self.preview)
        describe(
            self.zoom,
            "Change the preview magnification without changing the output scale.",
        )
        self.back = button(
            "‹",
            lambda: self.page.setCurrentIndex(self.page.currentIndex() - 1),
            "Previous report page",
        )
        self.forward = button(
            "›",
            lambda: self.page.setCurrentIndex(self.page.currentIndex() + 1),
            "Next report page",
        )
        line = W.QHBoxLayout()
        line.addWidget(self.back)
        line.addWidget(self.page, 1)
        line.addWidget(self.forward)
        line.addWidget(self.zoom)
        view.addLayout(line)
        self.scroll = W.QScrollArea()
        self.scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.scroll.setStyleSheet(
            "QScrollArea{background:#cddce2;border:1px solid #b6c9d1}"
        )
        self.preview_page = W.QLabel()
        self.scroll.setWidget(self.preview_page)
        view.addWidget(self.scroll, 1)
        self.status = W.QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        footer = W.QHBoxLayout()
        footer.addWidget(self.status, 1)
        footer.addWidget(
            button("Close", self.reject, "Close the report and return to the model.")
        )
        view.addLayout(footer)
        self.rebuild()

    def select(self, all_stages):
        for i in range(self.stages.count()):
            self.stages.item(i).setCheckState(
                Qt.CheckState.Checked
                if all_stages or i == self.current
                else Qt.CheckState.Unchecked
            )

    def selected(self):
        return [
            i
            for i in range(self.stages.count())
            if self.stages.item(i).checkState() == Qt.CheckState.Checked
        ]

    def changed(self):
        self.book = None
        self.status.setText("Updating preview…")
        self.refresh.start()

    def values(self):
        return {
            k: v
            for k, field in self.details.items()
            if (v := (field.toPlainText() if k == "notes" else field.text()).strip())
        }

    def remember(self):
        if len(self.values().get("notes", "")) > 5000:
            self.status.setText("Limit design notes to 5,000 characters.")
            return
        self.parent().set_report_details(self.values())
        self.status.setText("Project details updated. Save the model to retain them.")

    def rebuild(self):
        self.refresh.stop()
        self.book = None
        previous = max(0, self.page.currentIndex())
        self.page.clear()
        self.preview_page.clear()
        try:
            selected = self.selected()
            self.project["report"] = self.values()
            if len(self.project["report"].get("notes", "")) > 5000:
                raise ValueError("Limit design notes to 5,000 characters.")
            options = {k for k, w in self.controls.items() if w.isChecked()}
            self.book = build_report(
                self.project,
                selected,
                options,
                "A4" if self.paper.currentIndex() else "Letter",
            )
            count = len(self.book.pages)
            self.page.addItems(
                [
                    f"{i + 1} / {count}    {title}"
                    for i, title in enumerate(self.book.titles)
                ]
            )
            self.page.setCurrentIndex(min(previous, count - 1))
            self.status.setText(
                f"{len(selected)} {'stage' if len(selected) == 1 else 'stages'}   ·   {count} pages   ·   Stored calculations only"
            )
        except (
            ArithmeticError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            RuntimeError,
            OSError,
        ) as exc:
            self.book = None
            self.status.setText(str(exc))
        for w in (self.print_btn, self.pdf_btn, self.package_btn):
            w.setEnabled(bool(self.book))
        self.preview()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "scroll"):
            C.QTimer.singleShot(0, self.preview)

    def preview(self):
        n = self.page.currentIndex()
        self.back.setEnabled(n > 0)
        self.forward.setEnabled(0 <= n < self.page.count() - 1)
        if not self.book or n < 0:
            return
        vp = self.scroll.viewport().size()
        ratio = self.book.height / 1200
        width = max(
            120,
            int(
                [
                    min(vp.width() - 24, (vp.height() - 20) / ratio),
                    vp.width() - 32,
                    816,
                    1224,
                ][self.zoom.currentIndex()]
            ),
        )
        pix = G.QPixmap(width * 2, round(width * ratio) * 2)
        pix.fill(Qt.GlobalColor.white)
        p = G.QPainter(pix)
        try:
            self.book.paint(p, n, pix.rect())
        finally:
            p.end()
        pix.setDevicePixelRatio(2)
        self.preview_page.setPixmap(pix)
        self.preview_page.adjustSize()
        self.scroll.verticalScrollBar().setValue(0)

    def ready(self):
        if not self.book:
            self.rebuild()
        return bool(self.book)

    def save(self, package):
        if not self.ready():
            return
        ext, title = (
            (".zip", "Review package") if package else (".pdf", "Calculation report")
        )
        path, _ = W.QFileDialog.getSaveFileName(
            self, "Save " + title, title + ext, f"{title} (*{ext})"
        )
        if not path:
            return
        if not path.lower().endswith(ext):
            path += ext
            if (
                Path(path).exists()
                and W.QMessageBox.question(self, "Replace existing file?", path)
                != W.QMessageBox.StandardButton.Yes
            ):
                return
        try:
            self.export(Path(path), package)
            self.remember()
            self.status.setText("Saved " + path)
        except (
            ArithmeticError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            RuntimeError,
            OSError,
        ) as exc:
            W.QMessageBox.warning(self, "Could not save report", str(exc))

    def export(self, path, package=False):
        """Finish writing before replacing an existing report."""
        if not self.ready():
            raise ValueError(self.status.text())
        path = Path(path)
        data = self.book.pdf()
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            temp = Path(f.name)
        try:
            if package:
                write_package(temp, self.project, self.selected(), data)
            else:
                temp.write_bytes(data)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

    def print_report(self):
        if not self.ready():
            return
        printer = P.QPrinter(P.QPrinter.PrinterMode.HighResolution)
        printer.setPageSize(self.book.paper)
        printer.setDocName(self.project["site"]["name"] + " · Calculation review")
        dialog = P.QPrintDialog(printer, self)
        dialog.setMinMax(1, len(self.book.pages))
        dialog.setOption(P.QAbstractPrintDialog.PrintDialogOption.PrintPageRange, True)
        if dialog.exec() == W.QDialog.DialogCode.Accepted:
            try:
                self.book.print_to(
                    printer, printer.fromPage() or 1, printer.toPage() or None
                )
                self.remember()
            except OSError as exc:
                W.QMessageBox.warning(self, "Could not print report", str(exc))
