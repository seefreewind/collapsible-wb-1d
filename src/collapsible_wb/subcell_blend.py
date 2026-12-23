"""Stage-local LGL subcell blending. No state transfer or trajectory replay."""

from dataclasses import dataclass
from math import fsum

import numpy as np

from .material_flux import path_penalty, physical_production
from .physics import c2, flux, head, invert
from .solver_dg import DG


def low_faces(left, right, ml, mr):
    """Common-material LLF fluctuations with a physical entropy fallback."""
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
        bad = jump & (loss < 0.0)
        if bad.any():
            pl, pr, _, _ = path_penalty(left, right, ml, mr)
            dl, dr = np.where(bad, pl, dl), np.where(bad, pr, dr)
    return dl, dr


def fv_volume(u, fields, widths):
    ml = tuple(x[:, :-1] for x in fields)
    mr = tuple(x[:, 1:] for x in fields)
    dl, dr = low_faces(u[:, :, :-1], u[:, :, 1:], ml, mr)
    out = np.zeros_like(u)
    out[:, :, :-1] -= dl / widths[:-1]
    out[:, :, 1:] -= dr / widths[1:]
    return out


@dataclass
class BlendResult:
    u: np.ndarray
    history: list
    minimum: float
    mass_error: float
    retries: int
    fv_cells: int


class BlendDG(DG):
    """Unmodified DG volume with optional LLF shock faces and FV volume corrections."""

    def __init__(
        self, *args, relative=0.15, absolute=1e-8, outlet=None, sensor=None, **kwargs
    ):
        super().__init__(*args, **kwargs)
        if not self.balanced or not 0 <= relative < 1 or absolute <= 0:
            raise ValueError("invalid balance or area thresholds")
        if self.periodic and outlet is not None:
            raise ValueError("reservoir requires open ends")
        self.relative, self.floor = relative, absolute * self.r
        self.outlet, self.sensor = outlet, sensor
        self.fv_cells = 0
        self.shock_cells = None

    def faces(self, u, fields):
        dl, dr, diss = super().faces(u, fields)
        if self.shock_cells is not None and self.shock_cells.any():
            mask = (self.shock_cells | np.roll(self.shock_cells, -1))[: dl.shape[1]]
            i = np.flatnonzero(mask)
            j = (i + 1) % self.m.n
            ml = tuple(x[i, -1] for x in fields)
            mr = tuple(x[j, 0] for x in fields)
            dl[:, i], dr[:, i] = low_faces(u[:, i, -1], u[:, j, 0], ml, mr)
        return dl, dr, diss

    def high(self, u, t):
        self.shock_cells = None if self.sensor is None else self.sensor(u, t)
        rate = super().rhs(u, t)[0]
        transfer = 0.0 if self.periodic else u[1, 0, 0] - u[1, -1, -1]
        if self.outlet is not None:
            end = u[:, -1, -1]
            correction = self.outlet(end) - flux(*end, self.k[-1, -1], self.r[-1, -1])
            rate[:, -1, -1] -= correction / self.m.weights[-1]
            transfer -= correction[0]
        return rate, transfer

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
            return fv_volume(state, fields, self.m.weights) - high

        delta = correction(v)
        if self.reference is not None:
            delta -= correction(self.reference[:, selected])
        return delta

    def blended_rhs(self, u, t, alpha):
        weight = np.broadcast_to(alpha, (self.m.n,))
        if not np.all((weight >= 0) & (weight <= 1)):
            raise ValueError("invalid blend")
        rate, transfer = self.high(u, t)
        idx = np.flatnonzero(weight > 0)
        if idx.size:
            rate[:, idx] += weight[idx, None] * self.difference(u, t, idx)
        return rate, transfer

    def stage(self, initial, u, t, dt, rk, forced):
        rate, transfer = self.high(u, t)
        high = initial + rk * (u - initial + dt * rate) if rk != 1 else u + dt * rate
        safe = np.maximum(self.floor, self.relative * u[0])
        alpha = np.broadcast_to(forced, (self.m.n,)).astype(float, copy=True)
        if not np.all((alpha >= 0) & (alpha <= 1)):
            raise ValueError("invalid forced blend")
        if self.shock_cells is not None:
            alpha[self.shock_cells] = 1.0
        idx = np.flatnonzero((alpha > 0) | (high[0] < safe).any(axis=1))
        if idx.size:
            delta = rk * dt * self.difference(u, t, idx)
            need = safe[idx] - high[0, idx]
            violated = need > 0
            if np.any(violated & (delta[0] <= need)):
                raise FloatingPointError("infeasible FV stage")
            ratio = np.divide(need, delta[0], out=np.zeros_like(need), where=violated)
            minimum = ratio.max(axis=1)
            minimum = np.where(minimum > 0, np.nextafter(minimum, 1.0), 0.0)
            alpha[idx] = np.maximum(alpha[idx], minimum)
            high[:, idx] += alpha[idx, None] * delta
        if not np.isfinite(high).all() or np.any(high[0] < safe):
            raise FloatingPointError("inadmissible blended stage")
        return high, alpha, transfer

    def advance(
        self, state, start, end, cfl=0.32, force=0.0, max_steps=50000, observer=None
    ):
        u = np.array(state, float, copy=True)
        if (
            end < start
            or cfl <= 0
            or np.any(u[0] < self.floor)
            or not np.isfinite(u).all()
        ):
            raise ValueError("invalid initial state or time")
        history, integrals = [], []
        self.fv_cells = 0
        minimum, retries, t = u[0].min(), 0, start
        while t < end:
            if len(history) >= max_steps:
                raise RuntimeError(f"step limit at {t}")
            speed = np.max(abs(u[1] / u[0]) + np.sqrt(c2(u[0], self.k, self.r)))
            dt = min(end - t, cfl / (self.m.n * (2 * self.m.p + 1) * speed))
            for attempt in range(40):
                if t + dt <= t:
                    raise FloatingPointError(f"clock underflow at {t}")
                v, weights, fluxes, low = u, [], [], minimum
                try:
                    with np.errstate(over="raise", invalid="raise", divide="raise"):
                        for frac, rk in ((0.0, 1.0), (1.0, 0.25), (0.5, 2 / 3)):
                            ts = t + frac * dt
                            forced = force(ts) if callable(force) else force
                            v, alpha, b = self.stage(u, v, ts, dt, rk, forced)
                            low = min(low, v[0].min())
                            weights.append(alpha)
                            fluxes.append(b)
                    break
                except FloatingPointError:
                    retries += 1
                    dt *= 0.5
            else:
                raise FloatingPointError(f"retry limit at {t}")
            integrals.append(dt * (fluxes[0] + fluxes[1] + 4 * fluxes[2]) / 6)
            t += dt
            u, minimum = v, low
            if observer is not None:
                observer(t, u)
            peak = np.max(weights, axis=0)
            history.append(
                dict(
                    t=t,
                    active_blend_fraction=np.mean(peak > 0),
                    max_alpha_m=peak.max(),
                    last_stage_pure=np.mean(alpha == 0),
                    rejected=attempt,
                    min_area=v[0].min(),
                )
            )
        error = self.m.integral(u[0] - state[0]) - fsum(integrals)
        return BlendResult(u, history, minimum, error, retries, self.fv_cells)
