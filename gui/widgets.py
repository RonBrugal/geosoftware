"""Declarative form builder: turn a list of Field specs into a Qt input form.

Each panel declares its inputs as Field(...) entries; FormBuilder renders the
matching editors and `values()` returns a {key: value} dict. This mirrors the
existing CLI convention in cli.py (prompt_float(label, default)) — a label, a
default, and units — so panels don't hand-code six different forms.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from gui.descriptions import CALCULATOR
from gui.hover_help import describe
from gui.qt import Qt, QtWidgets


@dataclass
class Field:
    """One input row.

    kind:
        'float'  -> QDoubleSpinBox
        'int'    -> QSpinBox
        'choice' -> QComboBox (choices = list of (label, value))
    """

    key: str
    label: str
    default: float = 0.0
    units: str = ""
    kind: str = "float"
    minimum: float = 0.0
    maximum: float = 1.0e9
    decimals: int = 3
    step: float = 1.0
    choices: Sequence[tuple[str, object]] | None = None


class FormBuilder(QtWidgets.QWidget):
    """Builds editors from Field specs; `values()` returns {key: value}."""

    def __init__(self, fields, parent=None, *, context=""):
        super().__init__(parent)
        self._fields = list(fields)
        self._context = context
        self._editors = {}

        form = QtWidgets.QFormLayout(self)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        form.setFieldGrowthPolicy(
            QtWidgets.QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow
        )
        for f in self._fields:
            editor = self._make_editor(f)
            self._editors[f.key] = (f, editor)
            label = f.label if not f.units else f"{f.label} ({f.units})"
            form.addRow(label, editor)
            self.update_help(f, editor)

    def update_help(self, field, editor):
        key = f"{self._context}.{field.key}"
        text = CALCULATOR.get(key) or CALCULATOR.get(field.key)
        if text:
            describe(editor, text, self.layout().labelForField(editor))

    def _make_editor(self, f):
        if f.kind == "choice":
            box = QtWidgets.QComboBox()
            for text, val in f.choices or []:
                box.addItem(text, val)
            return box
        if f.kind == "int":
            sb = QtWidgets.QSpinBox()
            sb.setRange(int(f.minimum), int(f.maximum))
            sb.setSingleStep(int(f.step))
            sb.setValue(int(f.default))
            return sb
        sb = QtWidgets.QDoubleSpinBox()
        sb.setRange(f.minimum, f.maximum)
        sb.setDecimals(f.decimals)
        sb.setSingleStep(f.step)
        sb.setValue(float(f.default))
        return sb

    def set_row_visible(self, key, visible):
        """Show or hide a field and its label, preserving the input value."""
        self.layout().setRowVisible(self._editors[key][1], visible)

    def on_choice_changed(self, key, callback):
        self._editors[key][1].currentIndexChanged.connect(lambda *_: callback())

    def values(self):
        out = {}
        for key, (f, editor) in self._editors.items():
            if f.kind == "choice":
                out[key] = editor.currentData()
            else:
                out[key] = editor.value()
        return out

    def connect_changed(self, callback):
        """Call `callback` whenever any editor's value changes."""
        for f, editor in self._editors.values():
            if f.kind == "choice":
                editor.currentIndexChanged.connect(lambda *a: callback())
            else:
                editor.valueChanged.connect(lambda *a: callback())

    def apply_values(self, values):
        """Validate a batch before changing any editor. Never silently clamp."""
        pending = []
        for key, value in values.items():
            field, box = self._editors[key]
            if field.kind == "choice":
                index = next(
                    (i for i in range(box.count()) if box.itemData(i) == value), -1
                )
                if index < 0:
                    raise ValueError(f"Unsupported selection for {field.label}")
                pending.append((box.setCurrentIndex, index))
            else:
                if not box.minimum() <= value <= box.maximum():
                    raise ValueError(
                        f"{field.label} must be {box.minimum():g} to {box.maximum():g} {field.units}."
                    )
                pending.append((box.setValue, value))
        for setter, value in pending:
            setter(value)
