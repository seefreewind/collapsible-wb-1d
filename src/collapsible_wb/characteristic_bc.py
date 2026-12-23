"""Reservoir with fixed head 0.0072 at either end of a homogeneous cuff.

Outgoing characteristic in outward coordinates: w=v+I(A), I'=c/A.
At fixed head, dw/dv=1-v/c on the subcritical branch. Above its
maximum, the sonic discharge follows w (back pressure decouples).
"""

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from math import sqrt, log, exp

H = 0.5 * 0.12**2


def speed(a):
    return sqrt(10 * a**10 + 1.5 * a**-1.5)


def invariant(a):
    return quad(lambda z: speed(exp(z)), 0, log(a), epsabs=2e-14, epsrel=2e-14)[0]


def flux(a, q):
    return np.array([q, q * q / a + (10 / 11) * a**11 - 3 / sqrt(a) + 23 / 11])


def trace(a, q, normal):
    if normal not in (-1, 1) or a <= 0:
        raise ValueError
    v = normal * q / a
    if v >= speed(a):
        return a, q
    w = v + invariant(a)
    sonic = brentq(lambda x: 6 * x**10 - 0.25 * x**-1.5 - H, 0.1, 2, xtol=1e-15)
    g = invariant(sonic)
    if w >= g + speed(sonic):
        b = brentq(
            lambda x: invariant(x) + speed(x) - w, sonic, max(2.0, a), xtol=1e-15
        )
        return b, normal * b * speed(b)
    if w <= g - speed(sonic):
        return sonic, -normal * sonic * speed(sonic)
    b = brentq(
        lambda x: x**10 - x**-1.5 + 0.5 * (w - invariant(x)) ** 2 - H,
        sonic,
        1.01,
        xtol=1e-15,
    )
    return b, normal * b * (w - invariant(b))
