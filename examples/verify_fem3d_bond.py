"""RS3 Stress 14 reconstruction. SI metres, forces in MN. Experimental limits
read from Fig 14.2 are used to estimate the interface envelope. The blue
RS3 series is held out. This is not a blind prediction of the field tests.
"""

import csv
import sys

import numpy as np

from fem3d import Mesh, Solid
from fem3d_interaction import BondedBeam, BondEnvelope, beam_nodes


def pull(n=10, *, interface=None):
    x = np.linspace(0, 0.25, n + 1)
    m = Mesh.box(x, [-0.2, 0, 0.2], [-0.2, 0, 0.2], 1)
    axis = np.flatnonzero(np.all(m.xyz[:, 1:] == 0, axis=1))
    axis = axis[m.xyz[axis, 0].argsort()]
    m, beam = beam_nodes(m, axis)
    weights = np.full(n + 1, 0.25 / n)
    weights[[0, -1]] *= 0.5
    # Approximate average of lower and upper field forces. The average
    # levels off below the largest RS3 load, so use displacement control.
    movement = np.array([0, 1, 4, 8, 15, 24, 35, 48]) * 1e-3
    force = np.array([0, 19, 41, 55, 80, 91, 98, 100]) * 0.001 / 0.25
    envelope = BondEnvelope(movement, force, weights)
    if interface is not None:
        envelope = interface(weights, movement, force)
    radius = 0.0095
    member = BondedBeam(
        m,
        beam,
        axis,
        98600 * np.pi * radius**2,
        98600 * np.pi * radius**4 / 4,
        100,
        100,
        100,
        100,
        1,
        envelope=envelope,
    )
    s = Solid(m, 23747, 0.2, piles=[member])
    # Estimate lateral extent of elastic limestone and lock lateral surfaces.
    fixed = np.broadcast_to(
        (np.abs(m.xyz[:, 1:]) == 0.2).any(1)[:, None], m.xyz.shape
    ).copy()
    zero = np.zeros_like(m.xyz)
    state = s.solve(zero, fixed, member_active=[False])
    state = s.solve(zero, fixed, previous=state, member_active=[True])
    fixed[beam[0], 0] = True
    for mm, ref in zip(
        [0.5, 0.9, 3.0, 8.9, 17.1, 27.9, 40.1], [10, 20, 40, 60, 80, 100, 120]
    ):
        u = zero.copy()
        u[beam[0], 0] = -mm / 1000
        state = s.solve(zero, fixed, previous=state, prescribed=u, steps=3)
        geo = -state.reaction[beam[0], 0] * 1000
        hist = state.pile_state[0]
        yield [
            n,
            mm,
            geo,
            ref,
            100 * (geo / ref - 1),
            max(hist["total"]) * 1e3,
            abs(geo + hist["shaft"].sum() * 1e3),
            state.residual,
        ]


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "segments",
            "head_mm",
            "geo",
            "reference",
            "difference_pct",
            "max_slip_mm",
            "balance_kN",
            "residual",
        ]
    )
    for n in [10, 20]:
        w.writerows(pull(n))
