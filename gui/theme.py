"""Palette scoped to the project window."""

STYLE = """
QMainWindow, QWidget#workspace {background:#eff4f6; color:#19394a}
QWidget {font-size:13px; color:#1c3847}
QLabel {background:transparent}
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
QPushButton:disabled {color:#9caeba;background:#f5f8fa}
QPushButton#primary,QPushButton:checked {background:#00796e;color:white;border:1px solid #00796e;font-weight:600}
QPushButton#primary:hover,QPushButton:checked:hover {background:#00645e}
QSpinBox,QDoubleSpinBox,QLineEdit,QComboBox {background:white;border:1px solid #c9d8df;padding:5px 4px;border-radius:4px;selection-background-color:#16786d}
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
