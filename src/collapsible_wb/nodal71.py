"""Pressure-work redistribution for the Phase 69/70 LGL subcell operator."""

import numpy as np

from .adaptive70 import AdaptiveDG
from .physics import c2, wall


class NodalDG(AdaptiveDG):
    """Conservative entropy-neutral nodal lift. Same interface and stage paths."""

    def lift(self, state, fields):
        """Return the change in width-weighted low-order residuals."""
        a, q = state
        k, r, e = fields
        u = q / a
        m = self.m
        abar = a @ (m.w / 2)
        c_sq = c2(abar, k[:, 0], r[:, 0])

        def center(z):
            z = z - z[:, :1]
            return z - z.mean(axis=1, keepdims=True)

        b = center(e)
        # Width-weighted mismatch for a column at constant area and velocity.
        gap = -(b @ m.dxop.T) * m.weights
        half = 0.5 * np.diff(e)
        gap[:, :-1] += half
        gap[:, 1:] += half
        f = abar[:, None] * (gap - gap.mean(axis=1, keepdims=True))
        du = center(u)
        v0 = center(wall(a, k, r) - 0.5 * u * u)
        den = (b * b + v0 * v0 + c_sq[:, None] * du * du).sum(1, keepdims=True)
        ratio = lambda x: np.divide(x, den, where=den > 0, out=np.zeros_like(x))
        return np.stack(
            (
                -b * ratio((du * f).sum(1, keepdims=True)),
                f * ratio(((v0 + b) * b).sum(1, keepdims=True)),
            )
        )

    def conservative(self, state, fields, low):
        out = super().conservative(state, fields, low)
        if low:
            out += self.lift(state, fields) / self.m.weights
        return out


def locate_front(means, edges, radius=3):
    """Local equal-area diagnostic for one isolated step between flat plateaus.

    A uniform grid is required. No physical left/right state, propagation
    direction or true position is supplied. Never clips out-of-window fits.
    """
    a = np.asarray(means, dtype=float)
    edges = np.asarray(edges, dtype=float)
    if (
        a.ndim != 1
        or edges.shape != (len(a) + 1,)
        or not isinstance(radius, int)
        or radius < 1
        or len(a) < 2 * (radius + 3)
        or not np.isfinite(a).all()
        or not np.isfinite(edges).all()
    ):
        raise ValueError("invalid stencil or data")
    h = (edges[-1] - edges[0]) / a.size
    if h <= 0 or not np.allclose(np.diff(edges), h, rtol=1.0e-11, atol=0):
        raise ValueError("expected uniform grid")
    i = int(np.argmax(abs(np.diff(a)))) + 1
    l, r = i - radius, i + radius
    if l < 3 or r + 3 > len(a):
        raise ValueError("insufficient plateau data")
    left = np.median(a[l - 3 : l])
    right = np.median(a[r : r + 3])
    if abs(right - left) <= 64 * np.finfo(float).eps * max(abs(left), abs(right), 1.0):
        raise ValueError("unresolved step")
    x = edges[l] + h * np.sum(right - a[l:r]) / (right - left)
    if not edges[l] <= x <= edges[r]:
        raise ValueError("step falls outside fit window")
    return float(x)
