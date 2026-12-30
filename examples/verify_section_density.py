"""Second mesh on small section screens, selected by geometry alone.

Use about 450 triangles based on area scaling with a cap of 36 divisions.
Do not increase density for the cases with their own mesh protocols.
"""

import csv
import math
import sys
from pathlib import Path

from examples.audit_fem_five import read
from examples.verify_section_crossings import CROSSINGS
from examples.verify_section_inputs import COLUMNS, evaluate
from examples.verify_section_partitions import OPTIONS, ROCK


def targets(inputs):
    skip = set(CROSSINGS) | {
        "rs2_29clay",
        "vp069",
        "vp069_fine",
        "rs2_62a",
        "rs2_62b",
        "rs2_62c",
        "rs2_28a",
        "rs2_28b",
        "rs2_28c",
    }
    for row in inputs:
        key = Path(row["archive"]).stem
        if (
            row["density"] != "12"
            or key in skip
            or not row["triangles"]
            or row["status"] == "Spencer context"
        ):
            continue
        n = int(row["triangles"])
        if n < 175:
            yield row["archive"], min(36, math.ceil(12 * math.sqrt(450 / n)))


def calculate(folder, name, density):
    key = Path(name).stem
    mat = OPTIONS.get(key, ())
    return evaluate(
        folder / name, density, elastic_names=mat, reduce_tension=not mat or mat == ROCK
    )


if __name__ == "__main__":
    w = csv.DictWriter(sys.stdout, COLUMNS, lineterminator="\n")
    w.writeheader()
    for name, density in targets(read(Path(sys.argv[2]))):
        w.writerow(calculate(Path(sys.argv[1]), name, density))
        sys.stdout.flush()
