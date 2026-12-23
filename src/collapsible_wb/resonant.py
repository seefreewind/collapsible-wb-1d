"""Outgoing entropy-wave candidates for a serial material junction.

Each candidate belongs to a specified wave pattern. A list with several
contacts signals ambiguity. An empty list does not establish nonexistence.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, root

from .exact_riemann import Side
from .junction import Match, port_fluctuations
from .physics import invert


@dataclass(frozen=True)
class Wave:
    family: int
    kind: str
    speed_low: float
    speed_high: float

    def reflected(self):
        return Wave(-self.family, self.kind, -self.speed_high, -self.speed_low)


@dataclass(frozen=True)
class Candidate:
    match: Match
    left_waves: tuple[Wave, ...]
    right_waves: tuple[Wave, ...]
    entropy_production: float


def _side(state, material):
    return Side(state[0], state[1] / state[0], *material)


def _wave(side, a, family):
    """Wave from the incident state for family −1, to it for family +1."""
    if abs(a - side.a) <= 32 * np.finfo(float).eps * side.a:
        return ()
    if a > side.a:
        slope = (side.pi(a) - side.pi(side.a)) / (a - side.a)
        speed = side.u + family * np.sqrt(a / side.a * slope)
        return (Wave(family, "shock", speed, speed),)
    speeds = sorted((side.u + family * side.c(side.a),
                     side.velocity(a, family) + family * side.c(a)))
    return (Wave(family, "rarefaction", *speeds),)


def _star_area(left, right):
    def mismatch(a):
        return left.velocity(a, -1) - right.velocity(a, 1)

    lo, hi = sorted((left.a, right.a))
    while mismatch(lo) < 0 and lo > 1e-8 * left.r:
        lo *= .5
    while mismatch(hi) > 0 and hi < 10 * left.r:
        hi *= 2
    return brentq(mismatch, lo, hi, xtol=1e-14 * left.r)


def _homogeneous(left, right):
    """Two Lax waves within one material, independent of the contact solve."""
    a = _star_area(left, right)
    return _wave(left, a, -1) + _wave(right, a, 1)


def _sample_half(port, incident, ratios):
    a = _star_area(port, incident)
    ratios = np.asarray(ratios)
    result = np.broadcast_to(port.state(a, -1)[:, None], (2, ratios.size)).copy()
    for side, family in ((port, -1), (incident, 1)):
        waves = _wave(side, a, family)
        if not waves:
            continue
        wave = waves[0]
        exterior = ratios < wave.speed_low if family == -1 else ratios > wave.speed_high
        result[:, exterior] = np.array([side.a, side.a*side.u])[:, None]
        if wave.kind == "rarefaction":
            fan = np.flatnonzero((ratios >= wave.speed_low) & (ratios <= wave.speed_high))
            for i in fan:
                area = brentq(lambda z: side.velocity(z,family)+family*side.c(z)-ratios[i],
                              a, side.a, xtol=1e-14 * side.r)
                result[:, i] = side.state(area, family)
    return result


def sample(left, right, ml, mr, candidate, xi, right_mask=None):
    """Sample U at x/t. At a duplicated material node supply the side mask."""
    xi = np.asarray(xi, dtype=float)
    side = xi >= 0 if right_mask is None else np.broadcast_to(right_mask, xi.shape)
    result = np.empty((2, xi.size))
    r = side.ravel()
    l = ~r
    reflect = np.array([1., -1.])
    if l.any():
        result[:, l] = reflect[:, None]*_sample_half(
            _side(candidate.match.left*reflect, ml), _side(left*reflect, ml), -xi.ravel()[l]
        )
    if r.any():
        result[:, r] = _sample_half(_side(candidate.match.right, mr), _side(right, mr), xi.ravel()[r])
    return result.reshape((2, *xi.shape))


def _areas(equations, start):
    with np.errstate(over="raise", under="ignore", invalid="raise", divide="raise"):
        try:
            solution = root(equations, np.log(start), tol=1e-11)
            if np.max(abs(equations(solution.x))) < 5e-13:
                return np.exp(solution.x)
        except (FloatingPointError, OverflowError, ValueError):
            pass
    return None


def candidates(left, right, ml, mr):
    """Enumerate certified outgoing-wave patterns with a continuous Q and H.

    Patterns include subcritical two-wave contacts, an incident supercritical
    state, and either forward sonic trace bordering the stationary wave.
    Reversed patterns follow by reflecting the coordinate. The root searches
    are local. Selection between competing contacts requires a separate path
    or physical admissibility criterion.
    """
    states = np.array([left, right], dtype=float)
    materials = np.array([ml, mr], dtype=float)
    if (states.shape != (2, 2) or materials.shape != (2, 3)
            or not np.isfinite(states).all() or not np.isfinite(materials).all()
            or min(states[:, 0]) <= 0 or np.min(materials[:, :2]) <= 0):
        raise ValueError("positive areas and materials and finite states required")
    left, right = states
    l, r = _side(left, ml), _side(right, mr)
    found = []
    speed_tol = 1e-11 * (1 + max(abs(l.u), l.c(l.a), abs(r.u), r.c(r.a)))

    def accept(zl, zr, first, last, regime):
        if any(w.speed_high > speed_tol for w in first):
            return
        if any(w.speed_low < -speed_tol for w in last):
            return
        hl, hr = l.H(zl[0], zl[1]/zl[0]), r.H(zr[0], zr[1]/zr[0])
        if abs(hl-hr) > 1e-10*(1+max(abs(hl), abs(hr))):
            return
        match = Match(zl, zr, regime)
        dl, dr, loss = port_fluctuations(left, right, ml, mr, match)
        jump = right[1]*r.H(r.a, r.u) - left[1]*l.H(l.a, l.u)
        scale = 1 + abs(jump) + np.linalg.norm(dl) + np.linalg.norm(dr)
        if loss < -1e-11 * scale:
            return
        for other in found:
            if np.allclose([zl, zr], [other.match.left, other.match.right], rtol=2e-9, atol=2e-12):
                return
        found.append(Candidate(match, first, last, loss))

    def subcritical(z, side):
        return abs(z[1]/z[0]) <= side.c(z[0]) + speed_tol

    def two_waves(x):
        a, b = np.exp(x)
        u, v = l.velocity(a, -1), r.velocity(b, 1)
        return np.array([a*u-b*v, l.H(a, u)-r.H(b, v)])

    roots = _areas(two_waves, [l.a, r.a])
    if roots is not None:
        a, b = roots
        zl, zr = l.state(a, -1), r.state(b, 1)
        if subcritical(zl, l) and subcritical(zr, r):
            zr[1] = zl[1]
            accept(zl, zr, _wave(l, a, -1), _wave(r, b, 1), "subcritical")

    for reverse in (False, True):
        if reverse:
            upstream, downstream = _side(right*[1., -1.], mr), _side(left*[1., -1.], ml)
        else:
            upstream, downstream = l, r
        target_material = ml if reverse else mr

        def project(z):
            a, q = z
            b = invert(upstream.H(a, q/a), q, *target_material, branch="super")
            return np.array([float(b), q])

        def forward(zl, zr, first, regime):
            try:
                last = _homogeneous(_side(zr, target_material), downstream)
            except ValueError:
                return
            if reverse:
                accept(zr*[1., -1.], zl*[1., -1.],
                       tuple(w.reflected() for w in reversed(last)),
                       tuple(w.reflected() for w in reversed(first)), regime)
            else:
                accept(zl, zr, first, last, regime)

        a, u = upstream.a, upstream.u
        if u >= upstream.c(a):
            zl = np.array([a, a*u])
            try:
                zr = project(zl)
            except ValueError:
                pass
            else:
                forward(zl, zr, (), "supercritical")
        else:
            def sonic(a):
                return upstream.velocity(a, -1)-upstream.c(a)

            try:
                a0 = brentq(sonic, upstream.r*1e-7, a, xtol=1e-14 * upstream.r)
                zl = upstream.state(a0, -1)
                zr = project(zl)
            except ValueError:
                pass
            else:
                forward(zl, zr, _wave(upstream, a0, -1), "upstream-sonic")

        def throat(x):
            a, b = np.exp(x)
            u, c = upstream.velocity(a, -1), downstream.c(b)
            return np.array([a*u-b*c, upstream.H(a, u)-downstream.H(b, c)])

        for fraction in (.75, .35):
            roots = _areas(throat, [a, fraction * downstream.r])
            if roots is None:
                continue
            b, throat_area = roots
            zl = upstream.state(b, -1)
            if subcritical(zl, upstream):
                forward(zl, np.array([throat_area, zl[1]]),
                        _wave(upstream, b, -1), "downstream-sonic")
                break

    return found
