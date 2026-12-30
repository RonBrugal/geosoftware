"""Constitutive and boundary checks. These histories do not certify global slope safety."""

import sys
from pathlib import Path

import numpy as np

from examples.verify_fem3d_networks import read
from fem3d import Mesh, Solid
from fem3d_interaction import BondedBeam, ByrnePressure, JointNetwork, beam_nodes
from fem3d_paths import split_network


def network(folder, i, *, backtrack=False, max_iter=16, steps=1):
    mesh, faces, (E, nu, kn, kt, c, phi) = read(folder, i)
    m, a, b = split_network(mesh, faces)
    member = JointNetwork(m, a, b, kn, kt, c, phi)
    s = Solid(
        m,
        E,
        nu,
        gamma={13: 0.025506, 14: 0.01962, 15: 0.01962, 16: 0.027}[i],
        piles=[member],
    )
    x, y, z = m.xyz.T
    fixed = np.zeros_like(m.xyz, bool)
    fixed[np.isclose(z, z.min(), atol=1e-6)] = True
    for j, u in enumerate([x, y]):
        fixed[:, j] |= np.isclose(u, u.min(), atol=1e-6) | np.isclose(
            u, u.max(), atol=1e-6
        )
    r = s.solve(s.gravity(), fixed, max_iter=max_iter, backtrack=backtrack, steps=steps)
    q = r.pile_state[0]
    return (
        i,
        r.iterations,
        r.residual,
        q["gap"].max(),
        np.sum(q["total"] > 0),
        len(q["gap"]),
    )


def pile():
    m = Mesh.box([0, 1], [0, 1], np.arange(6.0), 1)
    soil = np.flatnonzero((m.xyz[:, :2] == 0).all(1))
    soil = soil[np.argsort(m.xyz[soil, 2])]
    m, beam = beam_nodes(m, soil)
    member = BondedBeam(m, beam, soil, 1e5, 1500, 1000, 500, 10, 2, 0.03)
    s = Solid(m, 5000, 0.25, piles=[member])
    fixed = np.ones_like(m.xyz, bool)
    fixed[beam[:-1]] = False
    state = None
    for u in [0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.03, 0]:
        prescribed = np.zeros_like(m.xyz)
        prescribed[beam[-1]] = [u * 0.1, 0, u]
        state = s.solve(
            0 * prescribed, fixed, previous=state, prescribed=prescribed, steps=4
        )
        history = state.pile_state[0]
        yield (
            u,
            state.reaction[beam[-1], 2],
            history["shaft"].sum(),
            abs(history["moment"]).max(),
            max(history["total"]),
        )


def cycles():
    model = ByrnePressure(15, 20000, 100)
    history = None
    for j, g in enumerate([0] + [0.003, -0.003] * 20 + [0]):
        p, history = model.advance([g], history)
        yield j, g, history[3][0], p[0], p[0] / 100


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print("joint,iterations,residual,max_gap,sliding_points,total_points")
        for i in (16, 15, 14, 13):
            try:
                print(
                    *network(Path(sys.argv[1]), i, backtrack=True), sep=",", flush=True
                )
            except (ValueError, ArithmeticError) as e:
                print(i, e, file=sys.stderr)
    else:
        print("head_m,axial_reaction_kN,bond_sum_kN,max_bending_kNm,max_slip_m")
        for row in pile():
            print(*row, sep=",")
        print("step,shear_strain,contraction,excess_kPa,ru")
        for row in cycles():
            print(*row, sep=",")
