"""Opt-in Phase 69 volume pair for cellwise constant wall properties.

The equilibrium split has compact support in the variation of head and
discharge, scaled by the within-cell external pressure variation. Outside
this support both volume operators telescope in momentum up to pressure work.
"""

import numpy as np

from .es_flux import secants, variables
from .physics import c2, head, potential
from .solver_dg import DG
from .sonic_path import SonicPathDG, project_reference, sonic_volume


def pair(left, right, k, r, de, dissipate=False):
    """Return entropy-compatible fluctuations, including A dp_e on each side."""
    a, q = left
    b, j = right
    ul, ur = q / a, j / b
    dp, dpi = secants(a, b, k, r)
    mean = np.divide(dpi, dp, out=np.array((a + b) / 2), where=dp != 0)
    u = (ul + ur) / 2
    mass = u * mean
    half = 0.5 * (potential(b, k, r) - potential(a, k, r) + mean * de)
    dl = np.stack((mass - q, u * mass - ul * q + half))
    dr = np.stack((j - mass, ur * j - u * mass + half))
    if dissipate:
        # Project LLF viscosity onto the entropy half-space at fixed states.
        dv = np.stack((np.sign(b - a) * dp + de - u * (ur - ul), ur - ul))
        du = right - left
        den = (dv * dv).sum(0)
        neg = np.minimum((dv * du).sum(0), 0.0)
        du = du - dv * np.divide(neg, den, out=np.zeros_like(den), where=den > 0)
        speed = np.maximum(
            abs(ul) + np.sqrt(c2(a, k, r)), abs(ur) + np.sqrt(c2(b, k, r))
        )
        dl -= 0.5 * speed * du
        dr += 0.5 * speed * du
    return dl, dr


class _Volume(DG):
    def rhs(self, U, t, pt=None):
        fields = self.fields(t if pt is None else pt)
        out = self.volume(U, fields, self.reference)
        out[1] -= self.drag * U[1] / U[0]
        left, right, loss = self.faces(U, fields)
        out[:, : left.shape[1], -1] -= left / self.m.weights[-1]
        if self.periodic:
            out[:, :, 0] -= np.roll(right, 1, axis=1) / self.m.weights[0]
        else:
            out[:, 1:, 0] -= right / self.m.weights[0]
        if self.source is not None:
            out += self.source(t)
        return out, loss


# BlendDG.high calls super().rhs. Insert the new volume before DG while
# retaining the existing stage, face and reservoir implementations.
class MomentumDG(SonicPathDG, _Volume):
    """Use with continuous pressure inside each cell and fixed cellwise walls."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.balanced or any(np.ptp(x, axis=1).any() for x in (self.k, self.r)):
            raise ValueError("requires balanced=True and cellwise constant K,A0")
        if self.reference is not None and not self.gamma:
            raise ValueError("reference is reserved for discrete friction equilibria")
        self.i, self.j = np.triu_indices(self.m.p + 1, 1)

    def weight(self, state, fields, ref):
        a, q = state
        k, r, e = fields
        h = head(a, q, k, r, e)
        span = np.ptp(e, axis=1)
        if ref is not None:
            h = h - head(*ref, k, r, e)
        d = (
            np.ptp(h, axis=1)
            + np.ptp(q, axis=1) * np.sqrt(c2(r[:, 0], k[:, 0], r[:, 0])) / r[:, 0]
        )
        ratio = np.divide(d, span, out=np.ones_like(d), where=span > 0)
        return (1 - np.minimum(1.0, ratio) ** 2) ** 2

    def conservative(self, state, fields, low):
        k, r, e = fields
        out = np.zeros_like(state)
        if low:
            dl, dr = pair(
                state[:, :, :-1], state[:, :, 1:], k[:, :1], r[:, :1], np.diff(e), True
            )
            out[:, :, :-1] -= dl / self.m.weights[:-1]
            out[:, :, 1:] -= dr / self.m.weights[1:]
        else:
            i, j = self.i, self.j
            dl, dr = pair(
                state[:, :, i], state[:, :, j], k[:, :1], r[:, :1], e[:, j] - e[:, i]
            )
            D = self.m.dxop
            for s, (l, b) in enumerate(zip(i, j)):
                out[:, :, l] -= 2 * D[l, b] * dl[:, :, s]
                out[:, :, b] += 2 * D[b, l] * dr[:, :, s]
        return out

    def volume(self, state, fields, ref, low=False):
        w = self.weight(state, fields, ref)
        out = self.conservative(state, fields, low)
        mask = w > 0
        if mask.any():
            v = state[:, mask]
            f = tuple(x[mask] for x in fields)
            if low:
                original = sonic_volume(v, f, self.m.weights)
            else:
                a, q = v
                h = head(a, q, *f)
                dq = (q - q[:, :1]) @ self.m.dxop.T
                original = -np.stack(
                    (dq, q / a * dq + a * ((h - h[:, :1]) @ self.m.dxop.T))
                )
            z = w[mask, None]
            out[:, mask] = (1 - z) * out[:, mask] + z * original
        return out

    def difference(self, u, t, selected):
        v = u[:, selected]
        self.fv_cells += len(selected)
        fields = tuple(x[selected] for x in self.fields(t))
        ref = None if self.reference is None else self.reference[:, selected]

        def delta(state):
            return self.volume(state, fields, ref, True) - self.volume(
                state, fields, ref
            )

        change = delta(v)
        if ref is not None:
            change = project_reference(
                change - delta(ref), variables(v, *fields), self.m.weights
            )
        return change
