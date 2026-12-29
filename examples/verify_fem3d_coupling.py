"""Independent verification of bond transfer, lateral bending and coupled fluid continuity."""

import numpy as np

from fem3d import Mesh, Solid
from fem3d_interaction import BondedBeam, ByrnePressure, beam_nodes


def cantilever(n):
    # Beam resting on continuous axial bond, laterally loaded with negligible lateral restraint.
    length, EA, EI, k = 5.0, 1e5, 1500.0, 4000.0
    dz = length / n
    m = Mesh.box([0, 1], [0, 1], np.linspace(0, length, n + 1), 1)
    soil = np.where((m.xyz[:, :2] == 0).all(1))[0]
    soil = soil[np.argsort(m.xyz[soil, 2])]
    m, beam = beam_nodes(m, soil)
    member = BondedBeam(m, beam, soil, EA, EI, k * dz, 1.0e-9, 1e6, 1e6, 0.1)
    solid = Solid(m, 1e4, 0.25, piles=[member])
    fixed = np.ones_like(m.xyz, bool)
    fixed[beam] = False
    fixed[beam[:2], :2] = True
    f = np.zeros_like(m.xyz)
    f[beam[-1]] = [1, 0, 1]
    r = solid.solve(f, fixed)
    lam = np.sqrt(k / EA)
    return [
        (r.displacement[beam[-1], 0], length**3 / (3 * EI)),
        (r.displacement[beam[-1], 2], 1 / (EA * lam * np.tanh(lam * length))),
    ]


def shaking(drained=False):
    m = Mesh.box([0, 1], [0, 1], [0, 0.5, 1], 2)
    s = Solid(m, 3000, 0.25, gamma=19)
    fixed = np.zeros_like(m.xyz, bool)
    fixed[:, 1] = True
    fixed[m.xyz[:, 2] == 0] = True
    drain = (m.vertices[:, 2] == 1) & drained
    gen = ByrnePressure(12, 3e4, 100, component=5)
    storage = 1e-4
    times = np.arange(1, 101) * 0.005

    def ag(t):
        return [1.2 * np.sin(8 * np.pi * t), 0, 0]

    rows = []
    generated = outflow = 0.0
    for r in s.consolidate(
        fixed,
        drain,
        0.002,
        9.81,
        times,
        np.zeros_like(m.xyz),
        storage=storage,
        acceleration=ag,
        cyclic=gen,
        tol=1e-10,
        max_cuts=3,
    ):
        generated += r["generated_volume"]
        outflow += r["drained_volume"]
        strain = s.strain(r["displacement"])[:, :3].sum(1).reshape(s.n, s.q).mean(1)
        p = r["pressure"][m.corners].mean(1)
        net = m.volume @ (strain + storage * p)
        rows.append(
            (
                r["time"],
                generated,
                outflow,
                net,
                net + outflow - generated,
                max(r["pressure"]),
            )
        )
    return np.array(rows)


if __name__ == "__main__":
    for n in [8, 16, 32, 64]:
        for kind, (obs, ref) in zip(["bending", "bond"], cantilever(n)):
            print(kind, n, obs, ref, 100 * (obs / ref - 1))
    for d in [False, True]:
        a = shaking(d)
        print(
            "top drained",
            d,
            "generated",
            a[-1, 1],
            "outflow",
            a[-1, 2],
            "max balance error",
            max(abs(a[:, 4])),
            "peak pressure",
            max(a[:, 5]),
        )
