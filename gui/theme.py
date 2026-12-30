"""Light surface colors for the desktop and its parameter editors."""

from gui.qt import QtGui


def desktop_palette():
    # Native controls and plot toolbar icons pick their colors before the
    # main window's stylesheet is applied, even on a dark system desktop.
    palette = QtGui.QPalette(QtGui.QColor("#eff4f6"))
    role = QtGui.QPalette.ColorRole
    palette.setColor(role.ToolTipBase, QtGui.QColor("#152f3e"))
    palette.setColor(role.ToolTipText, QtGui.QColor("white"))
    palette.setColor(role.Highlight, QtGui.QColor("#006b61"))
    palette.setColor(role.HighlightedText, QtGui.QColor("white"))
    palette.setColor(role.PlaceholderText, QtGui.QColor("#52616c"))
    return palette


STYLE = """
QMainWindow, QWidget#workspace, QDialog {background:#eff4f6}
QWidget {font-size:13px; color:#17212b; selection-background-color:#006b61; selection-color:white}
QLabel {background:transparent}
QScrollArea, QScrollArea > QWidget, FormBuilder {background-color:white}
QComboBox QAbstractItemView, QMenu {background:white; color:#17212b}
QMenu::item:selected {background:#006b61; color:white}
QHeaderView::section, QTableCornerButton::section {background:#e2edf0;color:#17212b;border:1px solid #c9d8df;padding:3px}
QFrame#sidebar {background:#122f40; border:none}
QLabel#brand {font-size:19px;font-weight:700;color:white;padding:6px}
QLabel#sideTitle {font-size:10px;font-weight:700;color:#8eb1bf;letter-spacing:1px;padding:8px}
QListWidget#navigation {background:#122f40;border:none;outline:none;color:#d9e6ed;font-size:13px}
QListWidget#navigation::item {padding:9px 6px;border-radius:5px;margin:1px 0}
QListWidget#navigation::item:hover {background:#22485b}
QListWidget#navigation::item:selected {background:#08796f;color:white;font-weight:600}
QLabel#caption {font-size:11px;color:#536c7c;font-weight:bold}
QLabel#small {font-size:12px;color:#526b78;padding:3px}
QLabel#sectionTitle {font-weight:700;font-size:17px;color:#183848}
QFrame#card,QTabWidget::pane {background:white;border:1px solid #d4e0e7;border-radius:7px}
QTabBar::tab {padding:10px 8px;background:#e5edef;color:#495f6c}
QTabBar::tab:selected {background:white;font-weight:600;color:#00766e;border-top:2px solid #007e72}
QWidget#siteEditor QScrollArea, QWidget#siteEditor QScrollArea QWidget,
QWidget#siteEditor QTabWidget QWidget {background-color:white}
QPushButton {border:1px solid #c9d8df;background:white;border-radius:5px;padding:6px 10px;font-weight:500}
QPushButton:hover {background:#e5f5f2;border-color:#479b96}
QPushButton#primary,QPushButton:checked {background:#00796e;color:white;border:1px solid #00796e;font-weight:600}
QPushButton#primary:hover,QPushButton:checked:hover {background:#00645e}
QPushButton:disabled,QPushButton#primary:disabled {color:#536572;background:#edf1f3;border:1px solid #c9d8df}
QSpinBox,QDoubleSpinBox,QLineEdit,QComboBox {background:white;border:1px solid #7c909c;padding:5px 4px;border-radius:4px}
QSpinBox:focus,QDoubleSpinBox:focus,QLineEdit:focus,QComboBox:focus {border:1px solid #00877e}
QLineEdit#siteName {background:transparent;border:1px solid transparent;font-size:19px;font-weight:bold}
QLineEdit#siteName:hover,QLineEdit#siteName:focus {border:1px solid #c1d4db;background:white}
QListWidget#materials,QTableWidget,QPlainTextEdit {background:white;border:1px solid #d4dfe4;border-radius:4px;gridline-color:#e2e9ed}
QListWidget#materials::item {padding:7px;border-radius:4px}
QListWidget#materials::item:selected {background:#deefec;color:#125951;font-weight:600}
QLabel#hint {background:#edf5f6;color:#345867;border-radius:5px;font-size:12px;padding:8px}
QLabel#alert {background:#fff0dc;color:#88430c;border-radius:5px;padding:8px}
QFrame#transfer {background:#fff;border:1px solid #d3e1e5;border-radius:6px}
"""

STYLE += """
QDialog#stageDialog {background:#f0f5f7}
QDialog#stageDialog QTableWidget {background:white;alternate-background-color:#f4f9fa;gridline-color:#dde8ed;selection-background-color:#08796f;selection-color:white}
QDialog#stageDialog QHeaderView::section {background:#e2edf0;color:#294756;font-size:12px;font-weight:600;border:none;padding:6px 2px}
QDialog#stageDialog QComboBox, QDialog#stageDialog QSpinBox,QDialog#stageDialog QDoubleSpinBox {border:1px solid #d7e4ea;border-radius:3px;}
QDialog#stageDialog QComboBox:focus,QDialog#stageDialog QSpinBox:focus,QDialog#stageDialog QDoubleSpinBox:focus {border:1px solid #08796f;}
"""

STYLE += """
QFrame#project { background:#122f40; border-radius:6px; }
QFrame#project QLabel#caption { color:#b8d6df; padding:0 10px; }
QFrame#project QLineEdit#siteName { color:white; font-size:15px; padding-left:16px; border-left:1px solid #547382; }
QFrame#project QLineEdit#siteName:focus { background:#204958; }
QFrame#workflow { background:white; border:1px solid #cbdce2; border-radius:6px; }
QPushButton#mode { background:#eaf1f4; border:1px solid #d5e3e8; color:#26485a; padding:8px 14px; font-weight:bold; }
QPushButton#mode:hover { background:#d6e9ec; }
QPushButton#mode:checked { background:#126b68; color:white; border-color:#126b68; }
QMenu {padding:5px;border:1px solid #c9d8df;}
QMenu::item {padding:6px 26px 6px 14px;}
"""
