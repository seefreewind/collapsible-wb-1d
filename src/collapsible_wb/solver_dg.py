"""LGL DGSEM. State layout (2, elements, nodes)."""

from dataclasses import dataclass
import numpy as np
from .physics import wall, head, c2, flux, entropy
from .es_flux import ec, roe, variables
from .limiters import MeanStepRejected, mean_step_limit, positive, damp
from .material_flux import entropy_checked_ghr, path_penalty


@dataclass
class Result:
    u: np.ndarray
    history: np.ndarray
    retries: int
    min_area: float
    mean_retries: int = 0


class DG:
    def __init__(
        self,
        mesh,
        k,
        r,
        pressure,
        gamma=0.0,
        source=None,
        periodic=True,
        reference=None,
        balanced=True,
        pressure_t=None,
        material_flux="ghr_es",
    ):
        if material_flux not in ("ghr_es", "path"):
            raise ValueError("unknown material-face flux")
        self.material_flux = material_flux
        self.m = mesh
        self.k, self.r = [
            np.broadcast_to(np.asarray(y, float), mesh.x.shape) for y in (k, r)
        ]
        if min(self.k.min(), self.r.min()) <= 0 or gamma < 0:
            raise ValueError("invalid material or drag")
        self.pressure, self.pressure_t = pressure, pressure_t
        self.gamma, self.source, self.periodic = gamma, source, periodic
        self.reference, self.balanced = reference, balanced
        self.drag = gamma
        if reference is not None and gamma and balanced:
            a, q = reference
            if not np.allclose(q, q.flat[0], rtol=1e-13, atol=0) or q.flat[0] == 0:
                raise ValueError("friction reference needs constant nonzero flow")
            h = head(a, q, self.k, self.r, pressure(0))
            self.drag = -a * a * ((h - h[:, :1]) @ mesh.dxop.T) / q
            if np.any(self.drag < 0):
                raise ValueError("underresolved steady resistance")

    def fields(self, t):
        return self.k, self.r, np.broadcast_to(self.pressure(t), self.m.x.shape)

    def faces(self, U, fields):
        # Outgoing right fluctuation and incoming left fluctuation per face.
        end = None if self.periodic else -1

        def pair(y):
            return y[..., :end, -1], np.roll(y[..., 0], -1, axis=-1)[..., :end]

        L, R = pair(U)
        (k, b), (r, s), (e, f) = map(pair, fields)
        # A nonzero pressure jump contributes -[pe]*F_A to physical production.
        # Classify the stored traces before any head or tolerance calculation.
        jump = (k != b) | (r != s) | (e != f)
        left = np.empty_like(L)
        right = np.empty_like(R)
        diss = 0.0
        if (~jump).any():
            i = ~jump
            l, z = L[:, i], R[:, i]
            d = roe(l, z, k[i], r[i])
            star = ec(l, z, k[i], r[i]) - 0.5 * d
            left[:, i] = star - flux(*l, k[i], r[i])
            right[:, i] = flux(*z, k[i], r[i]) - star
            diss = 0.5 * np.sum(
                d * (variables(z, k[i], r[i], 0) - variables(l, k[i], r[i], 0))
            )
        if jump.any():
            ml = (k[jump], r[jump], e[jump])
            mr = (b[jump], s[jump], f[jump])
            face_flux = entropy_checked_ghr if self.material_flux == "ghr_es" else path_penalty
            dl, dr, loss, _ = face_flux(L[:, jump], R[:, jump], ml, mr)
            left[:, jump], right[:, jump] = dl, dr
            diss += loss.sum()
        return left, right, diss

    def rhs(self, U, t, pt=None):
        m = self.m
        k, r, e = self.fields(t if pt is None else pt)
        a, q = U
        u = q / a

        def D(y):
            return (y - y[:, :1]) @ m.dxop.T

        if self.balanced:
            # Exact conservative flux differencing inside homogeneous elements.
            flat = (
                (np.ptp(k, axis=1) == 0)
                & (np.ptp(r, axis=1) == 0)
                & (np.ptp(e, axis=1) == 0)
            )
            if flat.all():
                F = np.empty_like(U, dtype=float)
                flat = slice(None)
            else:
                dq = D(q)
                F = -np.array([dq, u * dq + a * D(head(a, q, k, r, e))])
            if isinstance(flat, slice) or flat.any():
                V = U[:, flat]
                f = ec(
                    V[:, :, :, None],
                    V[:, :, None, :],
                    k[flat, :, None],
                    r[flat, :, None],
                )
                F[:, flat] = -2 * np.einsum(
                    "ij,knij->kni", m.dxop, f - f.diagonal(axis1=2, axis2=3)[..., None]
                )
        else:
            F = -np.array([D(q), D(q * u) + a * D(wall(a, k, r) + e)])
        F[1] -= self.drag * u
        l, z, diss = self.faces(U, (k, r, e))
        F[:, : l.shape[1], -1] -= l / m.weights[-1]
        if self.periodic:
            F[:, :, 0] -= np.roll(z, 1, axis=1) / m.weights[0]
        else:
            F[:, 1:, 0] -= z / m.weights[0]
        S = 0 if self.source is None else self.source(t)
        return F + S, diss

    def budget(self, U, t):
        """Integrated semidiscrete rate, work, boundary input, losses, residual."""
        a, q = U
        fields = self.fields(t)
        f, diss = self.rhs(U, t)
        v = variables(U, *fields)
        integ = self.m.integral
        et = 0 if self.pressure_t is None else self.pressure_t(t)
        rate = integ((v * f).sum(axis=0) + a * et)
        work = integ(a * et)
        if self.source is not None:
            work += integ((v * self.source(t)).sum(axis=0))
        g = q * head(a, q, *fields)
        boundary = 0 if self.periodic else g[0, 0] - g[-1, -1]
        loss = diss + integ(self.drag * (q / a) ** 2)
        return np.array([rate, work, boundary, loss, rate - work - boundary + loss])

    def solve(
        self,
        U,
        end,
        cfl=0.32,
        max_dt=np.inf,
        freeze=False,
        shock=False,
        floor=1e-12,
        monitor=False,
        mean_cfl=True,
    ):
        U = np.array(U, float, copy=True)
        if (
            U.shape != (2, *self.m.x.shape)
            or U[0].min() < floor
            or min(floor, max_dt, cfl) <= 0
            or end < 0
        ):
            raise ValueError("invalid initial data or controls")
        t = 0.0
        low = U[0].min()
        history = []
        retries = mean_retries = 0

        def stage(y):
            y = positive(y, self.m.w, floor)
            if shock:
                ref = 0 if self.reference is None else self.reference
                y = positive(
                    damp(y, self.m.w, ref, periodic=self.periodic), self.m.w, floor
                )
            return y

        while t < end:
            speed = np.max(abs(U[1] / U[0]) + np.sqrt(c2(U[0], self.k, self.r)))
            dt = min(end - t, max_dt, cfl / (self.m.n * (2 * self.m.p + 1) * speed))
            if monitor:
                history.append(
                    [
                        t,
                        self.m.integral(entropy(*U, *self.fields(t))),
                        *self.budget(U, t),
                    ]
                )
            pt = t if freeze else None
            for _ in range(40):
                if not np.isfinite(dt) or t + dt <= t:
                    raise FloatingPointError("time step underflow")
                low_stage = low
                try:
                    with np.errstate(over="raise", invalid="raise", divide="raise"):
                        v = U
                        for frac, alpha in ((0., 1.), (1., .25), (.5, 2/3)):
                            residual = self.rhs(v, t + frac * dt, pt)[0]
                            if mean_cfl and dt > mean_step_limit(
                                v[0], residual[0], self.m.w, floor
                            ):
                                raise MeanStepRejected
                            if frac == 0.:
                                proposal = U + dt * residual
                            else:
                                proposal = U + alpha * (v - U + dt * residual)
                            v = stage(proposal)
                            low_stage = min(low_stage, v[0].min())
                    break
                except FloatingPointError as exc:
                    mean_retries += isinstance(exc, MeanStepRejected)
                    dt *= 0.5
                    retries += 1
            else:
                raise FloatingPointError("failed to restore admissible means")
            low = low_stage
            U = v
            t += dt
        if monitor:
            history.append(
                [t, self.m.integral(entropy(*U, *self.fields(t))), *self.budget(U, t)]
            )
        return Result(U, np.asarray(history), retries, low, mean_retries)
