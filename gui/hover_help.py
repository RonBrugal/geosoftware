"""Native Qt hover help for form fields and editable table columns."""

from textwrap import fill

from gui.qt import QtWidgets as W


class HoverStyle(W.QProxyStyle):
    """Use the platform style with a deliberate pause before showing help."""

    def styleHint(self, hint, option=None, widget=None, returnData=None):
        if hint == W.QStyle.StyleHint.SH_ToolTip_WakeUpDelay:
            return 1800
        if hint == W.QStyle.StyleHint.SH_ToolTip_FallAsleepDelay:
            return 0
        return super().styleHint(hint, option, widget, returnData)


def describe(widget, text, label=None):
    """Share the same help across a label, its editor and nested controls."""
    tip = fill(text, width=60)
    if label is not None:
        tip = label.text() + "\n" + tip
        label.setToolTip(tip)
    widget.setToolTip(tip)
    widget.setAccessibleDescription(text)
    if isinstance(widget, W.QAbstractSpinBox):
        widget.lineEdit().setToolTip(tip)
    elif isinstance(widget, W.QComboBox):
        widget.view().setToolTip(tip)


def column_help(table, descriptions):
    """Store column help on the headers so new rows can reuse it."""
    for col, text in enumerate(descriptions):
        header = table.horizontalHeaderItem(col)
        header.setToolTip(header.text() + "\n" + fill(text, width=60))


def input_cell(table, col, text):
    cell = W.QTableWidgetItem(text)
    cell.setToolTip(table.horizontalHeaderItem(col).toolTip())
    return cell


_ACTIONS = {
    "New": "Start a new site model.",
    "Open…": "Load a saved site model.",
    "Save as…": "Save the current site model under a chosen file name.",
    "Use manual inputs": "Enter calculator values independently of the site model.",
    "Add layer": "Append a soil layer to the profile.",
    "Remove selected": "Delete the selected layer.",
    "Done": "Finish editing the pile model.",
    "Edit layers, section and group…": "Define the soil profile, pile cross section and pile group.",
    "Enter measured layers…": "Enter soil measurements by depth for the pile capacity calculation.",
    "Open pile model or example…": "Load pile geometry and soil data from a file.",
    "Import stress CSV…": "Load a depth profile of earthquake shear stresses.",
    "Use surface PGA": "Estimate cyclic stresses from peak ground acceleration at the surface.",
    "Profile, layers, loads and slip paths…": "Specify slope geometry, soil layers, loading and failure surfaces.",
    "Add row": "Append an entry to the current table.",
    "Delete selected row": "Remove the highlighted entry from the table.",
    "Add boring": "Create a new boring for field measurements.",
    "Remove boring": "Delete the selected boring and its measurements.",
    "Rebuild now": "Update the soil profile from the boring data.",
    "− Vertex": "Remove a point from the drawing.",
    "Remove": "Delete the selected model item.",
    "Solve flow": "Calculate water pressures and seepage for this model.",
    "Use for analysis": "Use the selected object as the input for related calculations.",
    "Remove station": "Delete a horizontal station from the cross section.",
    "Split band": "Divide the selected soil band into two layers.",
    "FEM…": "Configure finite element analysis for this stage.",
    "Apply settings": "Save the construction stage settings.",
    "FEM strength reduction": "Estimate stability by progressively reducing soil strength.",
    "Run flow only": "Calculate seepage through the construction stages.",
    "Run deformation + flow": "Calculate groundwater flow and ground movement through the stages.",
    "View on model": "Overlay the selected result on the cross section.",
    "Close": "Close this window.",
    "Cancel": "Discard edits in this dialog.",
    "Use settings": "Apply these analysis settings.",
    "Use layers": "Apply the entered soil profile to the calculation.",
}


def action_button(title, tip=""):
    button = W.QPushButton(title)
    describe(button, tip or _ACTIONS.get(title, title))
    return button
