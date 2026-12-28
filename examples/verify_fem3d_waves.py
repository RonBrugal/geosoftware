"""RS3 dynamic checks. Column and radial symmetry reductions and a strip on tetrahedra."""

import csv
import sys

import numpy as np
from scipy import sparse as sp

from fem3d import Mesh, Solid, factor


def harmonic(c):
    # Two shear columns with a zero-thickness frictionless cohesive joint at 100 m.
    rho, G, ks = 26.5 / 9.81, 1e7, 1e7
    dz = 2.0
    dt = 0.0002
    v = np.zeros(102)
    u = v.copy()
    M = np.full(102, rho * dz)
    M[[0, 50, 51, 101]] *= 0.5
    impedance = np.sqrt(rho * G)
    slip = 0.0
    for j in range(60001):
        tau = np.diff(u) * G / dz
        jump = u[51] - u[50]
        tau[50] = np.clip(ks * (jump - slip), -c, c)
        slip = jump - tau[50] / ks
        f = np.diff(np.r_[0, tau, 0])
        f[0] -= 4000 * np.sin(2 * np.pi * j * dt)
        f[[0, -1]] -= impedance * v[[0, -1]]
        if j % 50 == 0:
            yield j * dt, u[0], u[-1], slip
        v += dt * f / M
        u += dt * v


def blast():
    # Spherical radial displacement, unit solid angle, lumped mass.
    E, nu, rho = 24975000.0, 0.25, 16.75 / 9.81
    G = E / (2 + 2 * nu)
    lam = 2 * G * nu / (1 - 2 * nu)
    cp = np.sqrt((lam + 2 * G) / rho)
    a = 10.0
    r = np.linspace(a, 100, 901)
    dr = 0.1
    K = np.zeros((900, 2, 2))
    M = np.zeros(len(r))
    for xi in [0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3)]:
        R = r[:-1] + xi * dr
        N = np.array([1 - xi, xi])
        B = np.zeros((len(R), 3, 2))
        B[:, 0] = np.array([-1, 1]) / dr
        B[:, 1:] = N / R[:, None, None]
        K += (
            B.transpose(0, 2, 1)
            @ (2 * G * np.eye(3) + lam)
            @ B
            * (dr * 0.5 * R**2)[:, None, None]
        )
        M[:-1] += rho * N[0] * dr * 0.5 * R**2
        M[1:] += rho * N[1] * dr * 0.5 * R**2
    stiffness = sp.diags(
        [K[:, 1, 0], np.r_[K[:, 0, 0], 0] + np.r_[0, K[:, 1, 1]], K[:, 0, 1]],
        [-1, 0, 1],
        format="csr",
    )
    dt = 1e-5
    u = np.zeros(len(r))
    v = u.copy()
    samples = [20.5, 34.2, 48.7]
    alpha = 2 * G / (a * rho * cp)
    omega = np.sqrt(4 * G / (a * a * rho) - alpha**2)
    for j in range(3001):
        if j % 10 == 0:
            for R in samples:
                t = max(0, j * dt - (R - a) / cp)
                # Blake step solution from the outgoing wave potential at the cavity wall.
                A = -(a**3) / (4 * G)
                y = A * (
                    1
                    - np.exp(-alpha * t)
                    * (np.cos(omega * t) + alpha / omega * np.sin(omega * t))
                )
                dy = (
                    A
                    * np.exp(-alpha * t)
                    * (omega + alpha**2 / omega)
                    * np.sin(omega * t)
                )
                yield j * dt, R, u[round((R - a) / dr)], -y / R**2 - dy / (cp * R)
        f = -(stiffness @ u)
        f[0] += a * a
        f[-1] -= rho * cp * r[-1] ** 2 * v[-1]
        v += dt * f / M
        u += dt * v


def machine():
    # Imperial deck units. Tied vertical displacement of rigid 10 ft half-width.
    m = Mesh.box(
        np.r_[np.arange(0, 22, 2), np.arange(24, 161, 4)],
        [0, 4],
        np.arange(-80, 1, 4),
        1,
    )
    s = Solid(m, 11200000, 0.4, gamma=128.8)
    x, _, z = m.xyz.T
    patch = (x <= 10) & (z == 0)
    lock = np.c_[patch | (x == 0), np.ones(len(x), bool), np.zeros(len(x), bool)]
    free = np.flatnonzero(~lock.ravel())
    labels = np.arange(m.ndof)
    labels[2::3][patch] = 2 + 3 * np.flatnonzero(patch)[0]
    _, ind = np.unique(labels[free], return_inverse=True)
    P = sp.csr_matrix((np.ones(len(free)), (free, ind)), shape=(m.ndof, ind.max() + 1))
    K = P.T @ s.stiffness() @ P
    M = P.T @ s.mass(32.174) @ P
    C = (
        P.T
        @ s.absorbing((x[m.faces] == 160).all(1) | (z[m.faces] == -80).all(1), 32.174)
        @ P
    )
    f = P.T @ m.traction(patch[m.faces].all(1), [0, 0, -0.05]).ravel()
    dof = np.flatnonzero(f)[0]
    for ratio in [0.5, 1, 1.5, 2, 2.5]:
        dt = 0.0002
        damping = C + 5 * ratio * M + 0.0005 / ratio * K
        solve = factor(M + dt / 2 * damping + dt**2 / 4 * K)
        u = v = acc = np.zeros_like(f)
        for j in range(1, 1 + round(0.6283 / ratio / dt)):
            pred = u + dt * v + dt**2 / 4 * acc
            vp = v + dt / 2 * acc
            acc = solve(f * np.sin(100 * ratio * j * dt) - K @ pred - damping @ vp)
            u = pred + dt**2 / 4 * acc
            v = vp + dt / 2 * acc
            yield ratio, j * dt, u[dof]


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "case",
            "parameter",
            "time",
            "displacement",
            "analytical",
            "bottom_displacement",
            "slip",
        ]
    )
    for cap in (20, 100, 2500):
        for t, base, top, slip in harmonic(cap):
            w.writerow([8, cap, t, top, None, base, slip])
    for t, r, u, ref in blast():
        w.writerow([9, r, t, u, ref, None, None])
    for ratio, t, u in machine():
        w.writerow([10, ratio, t, u, None, None, None])
