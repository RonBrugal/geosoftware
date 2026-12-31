"""Thin Qt-binding shim.

The GUI is written against PyQt6 today because it is the only Qt binding that
runs on this machine (macOS 12 + Python 3.14): PySide6 publishes no Python 3.14
wheels, and its current Qt requires macOS 13+. PyQt6 6.7 (Qt 6.7) is the newest
Qt that still supports macOS 12.

All GUI modules import Qt names from HERE, never from PyQt6 directly. To switch
bindings later (e.g. to LGPL PySide6 once wheels exist), change only this file:
re-export QtCore/QtGui/QtWidgets from PySide6 and alias `Signal = QtCore.Signal`.
"""
from PyQt6 import QtCore, QtGui, QtPrintSupport, QtWidgets
from PyQt6.QtCore import Qt
from PyQt6.QtCore import pyqtSignal as Signal

__all__ = ["Qt", "QtCore", "QtGui", "QtPrintSupport", "QtWidgets", "Signal"]
