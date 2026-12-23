"""Characteristic boundary closures. States are (A,Q), materials (K,A0,pe)."""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq, root
from .physics import c2, wall, head

X, W = np.polynomial.legendre.leggauss(16)


def characteristic(U, m, sign):
    a, q = U
    k, r, _ = m

    def speed(b):
        # Integrate c d(log A) along the outgoing characteristic.
        h = 0.5 * np.log(b / a)
        return q / a + sign * h * np.dot(W, np.sqrt(c2(a * np.exp(h * (1 + X)), k, r)))

    return speed


def sound(a, m):
    return np.sqrt(c2(a, *m[:2]))


def sonic_area(q, m):
    r = m[1]
    return brentq(lambda a: a * sound(a, m) - abs(q), r * 1e-14, 10 * r, xtol=1e-14)


@dataclass
class Match:
    left: np.ndarray
    right: np.ndarray
    regime: str


def join(L, R, m, n):
    """Two-port contact with a possible critical downstream throat."""
    if min(L[0], R[0], *m[:2], *n[:2]) <= 0:
        raise ValueError("positive areas and materials required")

    def reverse(V):
        return np.array([V[0], -V[1]])

    def reflected():
        z = _forward(reverse(R), reverse(L), n, m)
        return Match(reverse(z.right), reverse(z.left), z.regime)

    if R[1] / R[0] <= -sound(R[0], n):
        return reflected()
    if L[1] / L[0] >= sound(L[0], m):
        return _forward(L, R, m, n)
    u = characteristic(L, m, -1)
    v = characteristic(R, n, 1)

    def eq(y):
        a, b = np.exp(y)
        x, z = u(a), v(b)
        return a * x - b * z, head(a, a * x, *m) - head(b, b * z, *n)

    sol = root(eq, np.log([L[0], R[0]]), tol=1e-11)
    a, b = np.exp(sol.x)
    q = a * u(a)
    if (
        np.linalg.norm(eq(sol.x)) < 2e-10
        and abs(u(a)) < sound(a, m)
        and abs(v(b)) < sound(b, n)
    ):
        return Match(np.array([a, q]), np.array([b, q]), "subcritical")
    if q < 0:
        return reflected()
    return _forward(L, R, m, n)


def _forward(L, R, m, n):
    a, q = L
    if q / a >= sound(a, m):
        ac = sonic_area(q, n)
        H = head(a, q, *m)
        gap = H - head(ac, q, *n)
        if gap >= -1e-12:
            b = (
                ac
                if gap <= 1e-12
                else brentq(lambda z: head(z, q, *n) - H, ac * 1e-6, ac)
            )
            return Match(
                np.array(L),
                np.array([b, q]),
                "supercritical" if gap > 1e-12 else "choked",
            )
        raise ValueError("blocked supercritical inflow needs a reflected shock")
    u = characteristic(L, m, -1)

    def critical(y):
        a, b = np.exp(y)
        q = b * sound(b, n)
        return a * u(a) - q, head(a, q, *m) - head(b, q, *n)

    sol = root(critical, np.log([a, 0.8 * n[1]]), tol=1e-11)
    a, b = np.exp(sol.x)
    if not np.linalg.norm(critical(sol.x)) < 1e-9 or u(a) > sound(a, m) + 1e-10:
        raise ValueError("no admissible downstream sonic throat")
    q = b * sound(b, n)
    return Match(np.array([a, q]), np.array([b, q]), "choked")


def inlet(U, m, flow):
    """Prescribed subcritical inflow with one outgoing characteristic."""
    v = characteristic(U, m, 1)
    a = U[0]
    for _ in range(16):
        u = v(a)
        if abs(a * u - flow) < 2e-14:
            if abs(u) >= sound(a, m):
                raise ValueError("inlet must be subcritical")
            return np.array([a, flow])
        a = max(0.5 * a, a - (a * u - flow) / (u + sound(a, m)))
    raise ValueError("inlet compatibility failed")


@dataclass(frozen=True)
class RCR:
    proximal: float
    distal: float
    compliance: float
    venous: float = 0.0

    def __post_init__(self):
        if min(self.distal, self.compliance) <= 0 or self.proximal < 0:
            raise ValueError("invalid RCR parameters")

    def outlet(self, U, m, pc):
        a, q = U
        if q / a >= sound(a, m):
            trace = np.array(U)
        else:
            k, r, e = m
            v = characteristic(U, m, -1)
            for _ in range(25):
                c = sound(a, m)
                u = v(a)
                if u >= c:
                    a = brentq(lambda x: v(x) - sound(x, m), a, U[0])
                    break
                res = wall(a, k, r) + e - pc - self.proximal * a * u
                if abs(res) < 2e-13:
                    break
                a = max(0.6 * a, a - res / (c * c / a + self.proximal * (c - u)))
            else:
                raise ValueError("RCR compatibility failed")
            if v(a) <= -sound(a, m):
                raise ValueError("supercritical backflow requires two data")
            trace = np.array([a, a * v(a)])
        return trace, (trace[1] - (pc - self.venous) / self.distal) / self.compliance


def port_fluctuations(left, right, material_left, material_right, match, *, dissipate=False):
    """Evaluate the physical node budget and optionally correct momentum.

    The port areas, common discharge and RCR states used by the characteristic
    solver are preserved. A correction introduces a numerical momentum
    exchange at the node. Use it only when that exchange is allowed.
    """
    from .es_flux import variables
    from .physics import flux

    dl = flux(*match.left, *material_left[:2]) - flux(*left, *material_left[:2])
    dr = flux(*right, *material_right[:2]) - flux(*match.right, *material_right[:2])
    vl, vr = variables(left, *material_left), variables(right, *material_right)
    jump_energy = right[1]*head(*right, *material_right) - left[1]*head(*left, *material_left)

    def production():
        return vl @ dl + vr @ dr - jump_energy

    loss = production()
    if not dissipate or loss >= 0:
        return dl, dr, loss

    # Avoid injecting a momentum fluctuation into a fixed upwind incident trace.
    velocities = np.array([vl[1], vr[1]])
    if match.regime != "subcritical":
        if np.array_equal(match.left, left):
            velocities[0] = 0.
        if np.array_equal(match.right, right):
            velocities[1] = 0.
    norm_squared = velocities @ velocities
    scale = abs(vl @ dl) + abs(vr @ dr) + abs(jump_energy)
    margin = 16*np.finfo(float).eps*scale
    if norm_squared == 0:
        if loss >= -margin:
            return dl, dr, loss
        raise ValueError("fixed-discharge momentum correction has no active velocity")
    delta = ((margin-loss)/norm_squared)*velocities
    dl[1] += delta[0]
    dr[1] += delta[1]
    return dl, dr, production()
