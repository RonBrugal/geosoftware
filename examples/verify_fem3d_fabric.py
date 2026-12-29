"""Weak-plane sensitivity on reconstructed RS3 sections. Dip direction clockwise from north."""

import csv
import sys

import numpy as np

from examples.verify_fem3d_prisms import GLE, prism
from fem3d import Solid
from fem3d_limit import strength_reduction


def normal(dip, direction):
    a, b = np.radians([dip, direction])
    return np.array([np.sin(a) * np.sin(b), np.sin(a) * np.cos(b), np.cos(a)])


def materials(i, mesh, opts):
    if i == 2:
        # Lower half as a ubiquitous horizontal discontinuity. No position of
        # the 900 psf liner is available and the profile is normalized.
        x = mesh.vertices[mesh.corners].mean(1)
        stations = np.unique(mesh.vertices[:, 0])
        top = [mesh.vertices[mesh.vertices[:, 0] == a, 2].max() for a in stations]
        basal = x[:, 2] < 0.5 * np.interp(x[:, 0], stations, top)
        opts["planes"] = [(normal(0, 0), 0, np.where(basal, 8, 20))]
    if i == 20:
        opts.update(
            c=120,
            phi=30,
            load=Solid(mesh, 1, 0.2, gamma=20).gravity(),
            planes=[(normal(a, b), 2, 12) for a, b in [(81, 132), (74, 49)]],
        )
    if i == 22:
        opts.update(
            c=20,
            phi=32,
            load=Solid(mesh, 1, 0.2, gamma=20).gravity(),
            planes=[(normal(27, 90), 15, 22)],
        )


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "case",
            "order",
            "reversed",
            "cells",
            "lower",
            "upper",
            "geo",
            "source",
            "reference",
            "difference_pct",
            "residual",
            "error",
        ]
    )
    for i in [2, 20, 22]:
        for rev in [False, True]:
            mesh, opts = prism(i, rev)
            materials(i, mesh, opts)
            ref = GLE[i]
            try:
                r = strength_reduction(mesh, **opts)
                fs = (r["lower"] + r["upper"]) / 2
                w.writerow(
                    [
                        i,
                        2,
                        rev,
                        len(mesh.cells),
                        r["lower"],
                        r["upper"],
                        fs,
                        "Slide3 GLE",
                        ref,
                        100 * (fs / ref - 1),
                        r["stable"]["residual"],
                        "",
                    ]
                )
            except ArithmeticError as exc:
                w.writerow(
                    [
                        i,
                        2,
                        rev,
                        len(mesh.cells),
                        "",
                        "",
                        "",
                        "Slide3 GLE",
                        ref,
                        "",
                        "",
                        str(exc),
                    ]
                )
            sys.stdout.flush()
