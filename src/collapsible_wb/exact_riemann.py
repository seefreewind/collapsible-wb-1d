"""Independent two-wave Riemann reference with a stationary material contact."""

from dataclasses import dataclass
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, root

AREA = np.pi * 0.003**2
SPEED = np.sqrt((3e5 * 0.1**3 / (12 * (1 - 0.5**2))) / 1050)
TIME = 0.5 / SPEED


@dataclass(frozen=True)
class Side:
    a: float
    u: float
    k: float
    r: float
    e: float = 0.0

    def c(self, a):
        z = a / self.r
        return np.sqrt(self.k * (10 * z**10 + 1.5 * z**-1.5))

    def pi(self, a):
        z = a / self.r
        return self.k * self.r * (10 * z**11 / 11 - 3 * z**-0.5)

    def H(self, a, u):
        z = a / self.r
        return self.e + self.k * (z**10 - z**-1.5) + 0.5 * u * u

    def velocity(self, a, sign):
        if a > self.a:
            change = np.sqrt(
                (self.pi(a) - self.pi(self.a)) * (a - self.a) / (a * self.a)
            )
        else:
            # Log area resolves rarefactions spanning several decades.
            change = quad(lambda x: self.c(self.a * np.exp(x)), 0., np.log(a/self.a),
                          epsabs=2e-14)[0]
        return self.u + sign * change

    def state(self, a, sign):
        return np.array([a, a * self.velocity(a, sign)])


def toro(i=4):
    """Toro & Siviglia (2013), Tables 1 and 2. Uniform pressure gauge set to zero."""
    l, u, k, r, v, b, s = {
        1: (3.2, 0.1, 60, 3.2, 0.2, 1, 1.1),
        2: (2.9, 0.2, 1, 3.2, 0.1, 100, 1.05),
        3: (3.42, 0.5, 1, 3.34, -0.1, 40, 1.15),
        4: (3.1, -0.2, 1, 3.1, 0.1, 30, 1.05),
    }[i]
    return Side(l * 1e-5 / AREA, u / SPEED, k, 1.0), Side(
        r * 1e-5 / AREA, v / SPEED, b, s
    )


class Exact:
    def __init__(self, L, R):
        self.sides = L, R

        def equations(x):
            a, b = np.exp(x)
            u, v = L.velocity(a, -1), R.velocity(b, 1)
            return [a * u - b * v, L.H(a, u) - R.H(b, v)]

        sol = root(equations, np.log([L.a, R.a]), tol=1e-12)
        if (
            np.max(abs(np.asarray(equations(sol.x)))) > 2e-10
            or not np.isfinite(sol.x).all()
        ):
            raise ValueError("star solve failed")
        self.areas = np.exp(sol.x)
        self.stars = [s.state(a, d) for s, a, d in zip(self.sides, self.areas, (-1, 1))]
        for s, (a, q), d in zip(self.sides, self.stars, (-1, 1)):
            if abs(q / a) >= s.c(a) or abs(s.u) >= s.c(s.a):
                raise ValueError("requires nonresonant subcritical data")

    def sample(self, xi, right=None):
        """Sample x/t. At duplicated contact nodes pass the right-element mask."""
        xi = np.asarray(xi)
        right = xi >= 0 if right is None else np.broadcast_to(right, xi.shape)
        out = np.empty((2, xi.size))
        for s, (a, q), d in zip(self.sides, self.stars, (-1, 1)):
            idx = np.flatnonzero(right.ravel() == (d == 1))
            y = d * xi.ravel()[idx]
            out[:, idx] = np.array([s.a, s.a * s.u])[:, None]
            if a > s.a:
                edge = d * (q - s.a * s.u) / (a - s.a)
            else:
                edge = d * q / a + s.c(a)
                for j in np.flatnonzero((y > edge) & (y < d * s.u + s.c(s.a))):
                    b = brentq(lambda z: d * s.velocity(z, d) + s.c(z) - y[j], a, s.a)
                    out[:, idx[j]] = s.state(b, d)
            out[:, idx[y <= edge]] = np.array([a, q])[:, None]
        return out.reshape((2, *xi.shape))


def comparison(n, p, case=4, end=0.05 / TIME, *, material_flux="path"):
    from .lgl_sbp import Mesh
    from .solver_dg import DG

    if n % 2:
        raise ValueError("align interface with a cell face")
    m = Mesh(n, p)
    right = np.arange(n)[:, None] >= n // 2
    L, R = toro(case)
    ref = Exact(L, R)
    k, r, a, u = [
        np.where(right, y, x) + 0 * m.x
        for x, y in [(L.k, R.k), (L.r, R.r), (L.a, R.a), (L.u, R.u)]
    ]
    dg = DG(m, k, r, lambda t: 0.0, periodic=False, material_flux=material_flux)
    U = dg.solve(np.array([a, a * u]), end).u
    exact = ref.sample((m.x - 0.5) / end, right)
    return m.x, U, exact, m.integral(abs(U - exact))
