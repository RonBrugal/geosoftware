"""Shared panel layout and Run flow.

A panel is: a parameter form on the left, a diagram canvas + results readout on
the right, and a Run button. Subclasses implement three hooks:

    fields()              -> list[Field]            (the input form)
    compute(values)       -> (plot_ctx, list[str])  (call the calculator)
    draw(ax, values, ctx) -> None                    (draw the diagram)

The base class wires them together: read form -> compute -> show results ->
clear canvas -> draw -> refresh, with errors surfaced in the results box.
"""

import traceback

from gui.plot_canvas import PlotCanvas
from gui.qt import Qt, QtWidgets
from gui.widgets import FormBuilder


class BasePanel(QtWidgets.QWidget):
    title = "Calculator"

    def __init__(self, window=None, parent=None):
        super().__init__(parent)
        self.window_ref = window  # MainWindow, for shared state (e.g. borings_data)

        # ---- left: title + form (scrollable) + Run ----
        self.form = FormBuilder(self.fields(), context=type(self).__name__)

        form_scroll = QtWidgets.QScrollArea()
        form_scroll.setWidgetResizable(True)
        form_scroll.setWidget(self.form)

        self.run_btn = QtWidgets.QPushButton("Run")
        self.run_btn.setDefault(True)
        self.run_btn.setToolTip(
            "Calculate results from the current inputs and refresh the plot."
        )
        self.run_btn.clicked.connect(self.on_run)

        title_lbl = QtWidgets.QLabel(self.title)
        title_lbl.setStyleSheet("font-size: 15px; font-weight: 600;")
        title_lbl.setWordWrap(True)

        left = QtWidgets.QWidget()
        left_v = QtWidgets.QVBoxLayout(left)
        left_v.addWidget(title_lbl)
        for wdg in self.extra_left_widgets():
            left_v.addWidget(wdg)
        left_v.addWidget(form_scroll, stretch=1)
        left_v.addWidget(self.run_btn)

        # ---- right: diagram + results ----
        self.canvas = PlotCanvas()
        self.results = QtWidgets.QPlainTextEdit()
        self.results.setReadOnly(True)
        self.results.setMaximumHeight(150)
        self.results.setStyleSheet("font-family: monospace;")

        if hasattr(window, "panel_finished"):
            from gui.site_editor import button

            self.pages = QtWidgets.QTabWidget()
            self.pages.addTab(left, "Inputs")
            report = QtWidgets.QWidget()
            layout = QtWidgets.QVBoxLayout(report)
            self.results.setMaximumHeight(16777215)
            layout.addWidget(self.results)
            layout.addWidget(
                button(
                    "Show plot",
                    lambda: window.show_plot(self),
                    "Display the computed plot in the model viewport.",
                )
            )
            layout.addWidget(
                button(
                    "Return to section",
                    window.section_view,
                    "Return to this stage and its active result overlay.",
                )
            )
            self.pages.addTab(report, "Report")
            outer = QtWidgets.QVBoxLayout(self)
            outer.setContentsMargins(0, 0, 0, 0)
            outer.addWidget(self.pages)
            self.run_btn.clicked.connect(lambda: window.panel_finished(self))
            return

        right = QtWidgets.QWidget()
        right_v = QtWidgets.QVBoxLayout(right)
        right_v.addWidget(self.canvas, stretch=1)
        right_v.addWidget(self.results)

        splitter = QtWidgets.QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([320, 880])

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(splitter)

    # ---- hooks for subclasses ----
    def extra_left_widgets(self):
        """Widgets to insert above the form (e.g. a boring selector). Override."""
        return []

    def fields(self):
        raise NotImplementedError

    def compute(self, values):
        """Return (plot_ctx, list_of_result_lines)."""
        raise NotImplementedError

    def draw(self, ax, values, plot_ctx):
        pass

    # ---- run flow ----
    def on_run(self):
        linked = hasattr(self.window_ref, "model_result")
        if linked:
            self.window_ref.editor.drop_result(type(self).__name__)
        try:
            values = self.form.values()
            plot_ctx, lines = self.compute(values)
            self.results.setPlainText("\n".join(lines))
            ax = self.canvas.clear()
            self.draw(ax, values, plot_ctx)
            self.canvas.refresh()
            if linked:
                try:
                    self.window_ref.model_result(self, plot_ctx)
                except (
                    ArithmeticError,
                    KeyError,
                    IndexError,
                    TypeError,
                    ValueError,
                ) as err:
                    self.results.appendPlainText(f"Overlay unavailable. {err}")
        except (TypeError, ValueError, ArithmeticError) as exc:
            self.canvas.clear()
            self.canvas.refresh()
            self.results.setPlainText(f"Check the analysis inputs. {exc}")
        except Exception as exc:  # surface errors instead of crashing the app
            self.results.setPlainText(f"Error: {exc}\n\n{traceback.format_exc()}")
