"""Opt-in sonic-path DG. See results/phase63/report.md for theorem hypotheses."""

import numpy as np

from .es_flux import variables
from .material_flux import entropy_checked_ghr, path_penalty, physical_production
from .physics import c2, flux, head, invert
from .solver_dg import DG
from .subcell_blend import BlendDG


def cuff_sensor(u, t):
    """Phase 62 dimensionless homogeneous sleeve sensor (K=A0=1)."""
    a, q = u
    return (np.ptp(a, axis=1) / a.max(axis=1) > 0.17) | (
        np.max(abs(q / a) / np.sqrt(c2(a, 1.0, 1.0)), axis=1) > 0.85
    )


def sonic_faces(left, right, ml, mr, *, return_mask=False):
    """Switch infeasible head projections and negative production to the dissipative path."""
    al, ql = left
    ar, qr = right
    kl, rl, el = ml
    kr, rr, er = mr
    use_left = (el > er) | ((el == er) & ((kl > kr) | ((kl == kr) & (rl >= rr))))
    common = tuple(np.where(use_left, l, r) for l, r in zip(ml, mr))
    src = tuple(np.where(use_left, r, l) for l, r in zip(ml, mr))
    area, q = np.where(use_left, right, left)
    projected = area.copy()
    jump = (kl != kr) | (rl != rr) | (el != er)
    clipped = np.zeros_like(jump)
    if jump.any():
        # Safeguarded Newton on log area, with the production branch inverse
        # for faces close to a sonic fold or outside the Newton basin.
        target = head(area, q, *src)
        sup = (q / area) ** 2 > c2(area, *src[:2])
        for _ in range(5):
            gap = target - head(projected, q, *common)
            slope = c2(projected, *common[:2]) - (q / projected) ** 2
            step = np.divide(
                gap, slope, out=np.zeros_like(gap), where=abs(slope) > 1e-12
            )
            projected *= np.exp(np.clip(step, -0.25, 0.25))
        err = abs(head(projected, q, *common) - target)
        wrong = ((q / projected) ** 2 > c2(projected, *common[:2])) != sup
        bad = jump & (wrong | (err > 2e-13 * (1 + abs(target))))
        if bad.any():
            projected[bad] = invert(
                target[bad], q[bad], *(x[bad] for x in common), sup[bad], clip=True
            )
        # Only a positive residual above the projection tolerance is a clip.
        clipped = jump & (
            head(projected, q, *common) - target > 1.0e-11 * (1 + abs(target))
        )
    a = np.where(use_left, al, projected)
    b = np.where(use_left, projected, ar)
    k, r = common[:2]
    speed = np.maximum(
        abs(ql / a) + np.sqrt(c2(a, k, r)), abs(qr / b) + np.sqrt(c2(b, k, r))
    )
    delta = flux(b, qr, k, r) - flux(a, ql, k, r)
    visc = speed * np.stack((b - a, qr - ql))
    dl, dr = 0.5 * (delta - visc), 0.5 * (delta + visc)
    if jump.any():
        loss = physical_production(left, right, ml, mr, dl, dr)
        bad = clipped | (jump & (loss < 0.0))
        if bad.any():
            pl, pr, _, _ = path_penalty(left, right, ml, mr)
            dl, dr = np.where(bad, pl, dl), np.where(bad, pr, dr)
    return (dl, dr, clipped) if return_mask else (dl, dr)


def sonic_volume(u, fields, widths):
    ml = tuple(x[:, :-1] for x in fields)
    mr = tuple(x[:, 1:] for x in fields)
    dl, dr = sonic_faces(u[:, :, :-1], u[:, :, 1:], ml, mr)
    out = np.zeros_like(u)
    out[:, :, :-1] -= dl / widths[:-1]
    out[:, :, 1:] -= dr / widths[1:]
    return out


def project_reference(delta, v, weights):
    """Project the reference-corrected volume difference onto a mass-neutral
    entropy half-space. Cells have independent constraints. No face is changed.
    """
    w = weights / weights.sum()

    def center(y):
        diff = y - y[:, :1]
        return diff - (diff @ w)[:, None]

    z = v.copy()
    z[0] = center(v[0])
    d = delta.copy()
    d[0] = center(delta[0])
    norm = (z * z).sum(axis=0) @ w
    excess = np.maximum((z * d).sum(axis=0) @ w, 0.0)
    factor = np.divide(excess, norm, out=np.zeros_like(norm), where=norm > 0)
    return d - z * factor[:, None]


class SonicPathDG(BlendDG):
    """Use advance for SSP-RK3 and blended_rhs for fixed cell weights.
    sensor=None activates only positivity blending. Pass sensor=cuff_sensor
    for the sleeve. A port callback takes (A,Q,outward normal) and returns
    (A_trace,Q_trace). No global entropy bound is assumed for such ports.
    """

    def __init__(self, *args, port=None, **kwargs):
        super().__init__(*args, **kwargs)
        if port is not None and (self.periodic or self.outlet is not None):
            raise ValueError("port requires nonperiodic ends without outlet")
        self.port = port

    def high(self, u, t):
        rate, transfer = super().high(u, t)
        if self.port is not None:
            for i, normal in ((0, -1), (-1, 1)):
                state = u[:, i, i]
                trace = self.port(*state, normal)
                if not np.isfinite(trace).all() or trace[0] <= 0:
                    raise ValueError("inadmissible boundary trace")
                material = self.k[i, i], self.r[i, i]
                if material == (1.0, 1.0):
                    # Preserve the reservoir benchmark's numerical evaluation of Pi.
                    from .characteristic_bc import flux as cuff_flux

                    change = cuff_flux(*trace) - cuff_flux(*state)
                else:
                    change = flux(*trace, *material) - flux(*state, *material)
                rate[:, i, i] -= normal * change / self.m.weights[i]
                transfer -= normal * change[0]
        return rate, transfer

    def faces(self, u, fields):
        dl, dr, diss = DG.faces(self, u, fields)
        # A small nonzero pressure jump still contributes entropy work.
        # The inherited high operator treats roundoff-sized jumps as zero.
        end = dl.shape[1]
        e = fields[2]
        el, er = e[:end, -1], np.roll(e[:, 0], -1)[:end]
        near = (el != er) & (abs(el - er) <= 2e-14 * (1 + abs(el) + abs(er)))
        if near.any():
            i = np.flatnonzero(near)
            j = (i + 1) % self.m.n
            ml = tuple(x[i, -1] for x in fields)
            mr = tuple(x[j, 0] for x in fields)
            dl[:, i], dr[:, i], _, _ = entropy_checked_ghr(
                u[:, i, -1], u[:, j, 0], ml, mr
            )
        changed = self.shock_cells is not None and self.shock_cells.any()
        if changed:
            idx = np.flatnonzero(
                (self.shock_cells | np.roll(self.shock_cells, -1))[: dl.shape[1]]
            )
            j = (idx + 1) % self.m.n
            ml = tuple(x[idx, -1] for x in fields)
            mr = tuple(x[j, 0] for x in fields)
            dl[:, idx], dr[:, idx] = sonic_faces(u[:, idx, -1], u[:, j, 0], ml, mr)
        if changed or near.any():
            left, right = (
                u[:, : dl.shape[1], -1],
                np.roll(u[:, :, 0], -1, axis=1)[:, : dl.shape[1]],
            )
            l = tuple(x[: dl.shape[1], -1] for x in fields)
            r = tuple(np.roll(x[:, 0], -1)[: dl.shape[1]] for x in fields)
            diss = physical_production(left, right, l, r, dl, dr).sum()
        return dl, dr, diss

    def entropy_residual(self, u, t, alpha):
        """Contract the actual blended residual after subtracting pe work.
        Uses physical end traces. Port corrections, if any, remain in the result.
        """
        f, _ = self.blended_rhs(u, t, alpha)
        fields = self.fields(t)
        if self.source is not None:
            f = f - self.source(t)
        g = u[1] * head(*u, *fields)
        boundary = 0.0 if self.periodic else g[0, 0] - g[-1, -1]
        return (
            self.m.integral(
                (variables(u, *fields) * f).sum(0) + self.drag * (u[1] / u[0]) ** 2
            )
            - boundary
        )

    def difference(self, u, t, selected):
        # Replace only the volume term. Outer face lifts and forcing cancel.
        from .es_flux import ec

        v = u[:, selected]
        fields = tuple(x[selected] for x in self.fields(t))
        k, r, e = fields
        self.fv_cells += len(k)

        def correction(state):
            a, q = state
            h = head(a, q, k, r, e)
            dq = (q - q[:, :1]) @ self.m.dxop.T
            high = -np.stack((dq, q / a * dq + a * ((h - h[:, :1]) @ self.m.dxop.T)))
            flat = (np.ptp(k, 1) == 0) & (np.ptp(r, 1) == 0) & (np.ptp(e, 1) == 0)
            if flat.any():
                w = state[:, flat]
                f = ec(
                    w[:, :, :, None],
                    w[:, :, None, :],
                    k[flat, :, None],
                    r[flat, :, None],
                )
                high[:, flat] = -2 * np.einsum(
                    "ij,knij->kni",
                    self.m.dxop,
                    f - f.diagonal(axis1=2, axis2=3)[..., None],
                )
            return sonic_volume(state, fields, self.m.weights) - high

        delta = correction(v)
        if self.reference is not None:
            delta -= correction(self.reference[:, selected])
            delta = project_reference(delta, variables(v, *fields), self.m.weights)
        return delta
