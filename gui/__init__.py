"""Desktop GUI layer for the geotechnical calculators.

This package is an additive presentation layer: it imports the existing
calculation classes (bearing_capacity, lateral_earth_pressures, ...) and wraps
them in Qt forms + matplotlib diagrams. The calculation modules, main.py, and
cli.py are untouched, so the golden tests in tests/ remain valid.
"""
