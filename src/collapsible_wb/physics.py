"""All variables dimensionless, state axis first. H includes external pressure."""

import numpy as np

M, N = 10.0, -1.5


def wall(a, k, a0):
    r = a / a0
    return k * (r**M - r**N)


def c2(a, k, a0):
    r = a / a0
    return k * (M * r**M - N * r**N)


def primitive(a, k, a0):
    """Integral of wall pressure from a0 to a."""
    r = a / a0
    return k * a0 * ((r ** (M + 1) - 1) / (M + 1) - (r ** (N + 1) - 1) / (N + 1))


def potential(a, k, a0):
    return a * wall(a, k, a0) - primitive(a, k, a0)


def flux(a, q, k, a0):
    return np.stack(np.broadcast_arrays(q, q * q / a + potential(a, k, a0)))


def head(a, q, k, a0, pe):
    return 0.5 * (q / a) ** 2 + wall(a, k, a0) + pe


def entropy(a, q, k, a0, pe):
    return 0.5 * q * q / a + primitive(a, k, a0) + a * pe


def entropy_flux(a, q, k, a0, pe):
    return q * head(a, q, k, a0, pe)


def _bisect(f, lo, hi):
    """Increasing zero crossing in log area ratio."""
    if np.any(f(lo) > 0) or np.any(f(hi) < 0):
        raise ValueError("root outside supported area range")
    for _ in range(58):
        mid = (lo + hi) * 0.5
        left = f(mid) < 0
        lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
    return np.where(abs(f(lo)) < abs(f(hi)), lo, hi)


def critical(q, k, a0):
    """Solve a² c² = q², strictly increasing for both exponents > -2."""
    b = (q / a0) ** 2 / k

    def residual(x):
        return M * np.exp((M + 2) * x) - N * np.exp((N + 2) * x) - b

    b = np.where(q == 0, 1.0, b)
    x = _bisect(residual, -340.0, 16.0)
    return np.where(q == 0, 0.0, a0 * np.exp(x))


def invert(h, q, k, a0, pe, branch="sub", *, clip=False):
    """Branch may be 'sub', 'super' or a boolean supercritical mask."""
    h, q, k, a0, pe = np.broadcast_arrays(*map(np.asarray, (h, q, k, a0, pe)))
    if (
        np.any(k <= 0)
        or np.any(a0 <= 0)
        or not all(np.isfinite(v).all() for v in (h, q, k, a0, pe))
    ):
        raise ValueError("invalid data")
    if isinstance(branch, str):
        if branch not in ("sub", "super"):
            raise ValueError("unknown branch")
        branch = branch == "super"
    sup = np.asarray(branch, dtype=bool)
    if np.any(sup & (q == 0)):
        raise ValueError("no supercritical rest state")
    ac = np.maximum(critical(q, k, a0), a0 * np.exp(-64.0))
    xc = np.log(np.where(q == 0, np.exp(-64.0), ac / a0))
    minimum = head(np.where(q == 0, a0, ac), q, k, a0, pe)
    gap = np.where(q == 0, np.inf, h - minimum)
    tol = 16 * np.finfo(float).eps * (1 + abs(h) + abs(minimum))
    if not clip and np.any(gap < -tol):
        raise ValueError("head below sonic minimum")
    sonic = gap <= tol

    def residual(x):
        value = head(a0 * np.exp(x), q, k, a0, pe) - h
        return np.where(sonic, x - xc, np.where(sup, -value, value))

    x = _bisect(residual, np.where(sup, -64.0, xc), np.where(sup, xc, 16.0))
    return np.where(sonic, ac, a0 * np.exp(x))
