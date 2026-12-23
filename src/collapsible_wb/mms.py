"""Analytic periodic manufactured solution with independent forcing."""

import numpy as np
from .physics import wall, c2
from .solver_dg import DG


def manufactured(mesh, gamma=0.12):
    d = 2 * np.pi
    x = d * (mesh.x % 1)
    k = 1 + 0.08 * np.cos(x)
    r = 1 + 0.04 * np.sin(x)

    def pressure(t):
        return 0.24 * np.sin(x - 15 * t) + 0.07 * np.cos(2 * x + 7 * t)

    def pt(t):
        return -3.6 * np.cos(x - 15 * t) - 0.49 * np.sin(2 * x + 7 * t)

    def exact(t):
        return np.array(
            [1 + 0.035 * np.sin(x - 3 * t), 0.45 + 0.08 * np.cos(x + 2 * t)]
        )

    def source(t):
        a, q = exact(t)
        u = q / a
        ax = 0.035 * d * np.cos(x - 3 * t)
        qx = -0.08 * d * np.sin(x + 2 * t)
        px = wall(a, k, r) * (-0.08 * d * np.sin(x)) / k + c2(a, k, r) * (
            ax / a - 0.04 * d * np.cos(x) / r
        )
        px += d * (0.24 * np.cos(x - 15 * t) - 0.14 * np.sin(2 * x + 7 * t))
        return np.array(
            [
                -3 * ax / d + qx,
                2 * qx / d + 2 * u * qx - u * u * ax + a * px + gamma * u,
            ]
        )

    return DG(mesh, k, r, pressure, gamma, source, pressure_t=pt), exact


def errors(p, n, end=0.08, **kw):
    from .lgl_sbp import Mesh

    model, exact = manufactured(Mesh(n, p))
    result = model.solve(exact(0), end, **kw)
    return np.sqrt(model.m.integral((result.u - exact(end)) ** 2))


def perturbation(n=16, p=2):
    from .lgl_sbp import Mesh
    from .physics import invert

    m = Mesh(n, p)
    x = m.x % 1
    k = 1 + 0.15 * np.sin(2 * np.pi * x)
    r = 1 + 0.1 * np.cos(2 * np.pi * x)
    e = 0.25 * np.sin(4 * np.pi * x)
    a = invert(0.6, 0.9, k, r, e)
    base = np.array([a, np.full_like(a, 0.9)])
    initial = base.copy()
    initial[0] += 1e-6 * np.exp(-180 * (x - 0.42) ** 2)

    def run(wb):
        model = DG(m, k, r, lambda t: e, balanced=wb)
        return model.solve(initial, 0.04).u - base

    return m.x, initial - base, run(True), run(False)
