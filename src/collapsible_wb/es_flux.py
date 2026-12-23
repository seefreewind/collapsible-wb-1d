"""Entropy conservative homogeneous flux and entropy-scaled Roe matrix."""

import numpy as np
from .physics import wall, potential, c2, M, N


def variables(U, k, r, e):
    a, q = U
    u = q / a
    return np.array([wall(a, k, r) + e - 0.5 * u * u, u])


def secants(a, b, k, r):
    """Stable symmetric differences of wall pressure and momentum potential."""
    low = np.minimum(a, b)
    gap = abs(b - a)
    x = np.log1p(gap / low)
    ratio = low / r
    dp = k * (ratio**M * np.expm1(M * x) - ratio**N * np.expm1(N * x))
    dpi = (
        k
        * low
        * (
            M / (M + 1) * ratio**M * np.expm1((M + 1) * x)
            - N / (N + 1) * ratio**N * np.expm1((N + 1) * x)
        )
    )
    return dp, dpi


def ec(L, R, k, r):
    a, b = L[0], R[0]
    u = 0.5 * (L[1] / a + R[1] / b)
    pl, pr = potential(a, k, r), potential(b, k, r)
    dp, dpi = secants(a, b, k, r)
    mean = np.divide(dpi, dp, out=np.array(0.5 * (a + b)), where=a != b)
    mass = u * mean
    return np.array([mass, u * mass + 0.5 * (pl + pr)])


def harten_hyman(lam, left, right):
    delta = np.maximum(0.0, np.maximum(lam - left, right - lam))
    return np.where(
        abs(lam) < delta,
        0.5 * (delta + lam**2 / np.where(delta > 0, delta, 1)),
        abs(lam),
    )


def roe(L, R, k, r):
    """Return positive matrix action R |Lambda| S R^T [v], without factor 1/2."""
    a, b = L[0], R[0]
    ul, ur = L[1] / a, R[1] / b
    u = (np.sqrt(a) * ul + np.sqrt(b) * ur) / (np.sqrt(a) + np.sqrt(b))
    _, dpi = secants(a, b, k, r)
    c = np.sqrt(
        np.divide(dpi, abs(b - a), out=np.array(c2(0.5 * (a + b), k, r)), where=a != b)
    )
    cl, cr = np.sqrt(c2(a, k, r)), np.sqrt(c2(b, k, r))
    dv = variables(R, k, r, 0) - variables(L, k, r, 0)
    d = np.zeros_like(dv)
    for sign in (-1, 1):
        lam = u + sign * c
        speed = harten_hyman(lam, ul + sign * cl, ur + sign * cr)
        z = speed * (dv[0] + lam * dv[1]) * (a + b) / (4 * c * c)
        d += np.array([z, lam * z])
    return d
