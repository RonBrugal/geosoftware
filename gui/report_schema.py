"""Shared report options and validation for saved calculation evidence."""

import base64
import math
from typing import NamedTuple


class ReportSection(NamedTuple):
    label: str
    description: str
    enabled: bool = True


REPORT_SECTIONS = {
    "geometry": ReportSection(
        "Section, coordinates and boundaries",
        "Draw the fitted model with stations, geometry, polygons, enabled objects, loads and boundary conditions.",
    ),
    "soil": ReportSection(
        "Materials and SPT samples",
        "Include primary material parameters and field boring values.",
    ),
    "all_soil": ReportSection(
        "Extended material parameters",
        "List all saved material parameters, including inactive defaults. This can add several pages.",
        enabled=False,
    ),
    "inputs": ReportSection(
        "Stage and calculator settings",
        "List stage solver options and available settings recorded by the panels.",
    ),
    "fields": ReportSection(
        "FEM fields and member actions",
        "Include field extrema, their node or cell indices, and peak member actions.",
    ),
    "history": ReportSection(
        "Step history and reduction trials",
        "List stage histories, time traces and strength-reduction trials. Long records can add many pages.",
    ),
    "checks": ReportSection(
        "3D analyses, slope and checks",
        "Include stored slope, solid and supplementary calculation output and warnings.",
    ),
    "plots": ReportSection(
        "Result maps and plots",
        "Show key FEM field maps and stored panel figures in the enabled analysis sections.",
    ),
    "all_maps": ReportSection(
        "Maps for every stored 2D field",
        "Generate maps of every stored 2D FEM field, including nodal and cell quantities. This can add many pages.",
        enabled=False,
    ),
    "slices": ReportSection(
        "Individual 2D slice forces",
        "Include critical 2D slice geometry and forces where captured. This also includes the slope panel.",
        enabled=False,
    ),
}
SECTIONS = {key: section.label for key, section in REPORT_SECTIONS.items()}
DEFAULTS = {key for key, section in REPORT_SECTIONS.items() if section.enabled}

TASKS = {
    "analysis": "2D FEM · Deformation",
    "hydraulic": "2D FEM · Groundwater",
    "safety": "2D FEM · Strength reduction",
    "quick": "Darcy flow",
}
IDENTITY = {
    "number": "Project number",
    "client": "Client",
    "location": "Location",
    "author": "Prepared by",
    "checker": "Reviewer",
    "revision": "Revision",
    "notes": "Scope and design assumptions",
}
TABLES = {"slices", "columns", "solid_nodes", "tetrahedra"}


def plot_image(capture):
    # Keep loading a project without embedded plots independent of Qt.
    from gui.qt import QtCore as C
    from gui.qt import QtGui as G

    raw = base64.b64decode(capture["plot"], validate=True)
    device = C.QBuffer()
    device.setData(raw)
    device.open(C.QIODevice.OpenModeFlag.ReadOnly)
    reader = G.QImageReader(device, b"png")
    reader.setAutoDetectImageFormat(False)
    size = reader.size()
    if not size.isValid() or max(size.width(), size.height()) > 2000:
        raise ValueError("Invalid saved report plot dimensions.")
    image = reader.read()
    if image.isNull():
        raise ValueError("Invalid saved report plot.")
    return image


def validate_capture(data):
    if not isinstance(data, dict) or not all(
        isinstance(data[k], str) for k in ("time", "note")
    ):
        raise ValueError("Missing report annotations.")
    if not all(isinstance(data.get(k, ""), str) for k in ("advanced", "plot")):
        raise ValueError("Invalid report annotations.")
    if not all(
        isinstance(row, list) and len(row) == 3 and all(isinstance(v, str) for v in row)
        for row in data["settings"]
    ):
        raise ValueError("Invalid saved calculation settings.")
    if "plot" in data:
        if len(data["plot"]) > 12_000_000:
            raise ValueError("Oversized report plot.")
        plot_image(data)
    for key, (header, rows) in data["tables"].items():
        if (
            key not in TABLES
            or not isinstance(header, list)
            or not 1 <= len(header) <= 24
            or not all(isinstance(k, str) for k in header)
            or not isinstance(rows, list)
            or not 1 <= len(rows) <= 500000
        ):
            raise ValueError("Invalid calculation table.")
        if key == "slices" and not {
            "local_x_ft",
            "local_base_ft",
            "width_ft",
            "angle_deg",
            "weight_lb_ft",
            "u_psf",
            "effective_normal_lb_ft",
        }.issubset(header):
            raise ValueError("Missing slice table headings.")
        for row in rows:
            if (
                not isinstance(row, list)
                or len(row) != len(header)
                or any(
                    v is not None
                    and (type(v) not in (int, float) or not math.isfinite(v))
                    for v in row
                )
            ):
                raise ValueError("Invalid calculation table values.")


def check_identity(data):
    if not isinstance(data, dict) or any(
        k not in IDENTITY
        or not isinstance(v, str)
        or len(v) > (5000 if k == "notes" else 120)
        for k, v in data.items()
    ):
        raise ValueError("Invalid report details.")
