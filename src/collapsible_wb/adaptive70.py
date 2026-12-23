"""Phase 70. Direction-independent, fractional activation of Phase 69 subcells."""

import numpy as np

from .momentum69 import MomentumDG
from .physics import wall


class AdaptiveDG(MomentumDG):
    """Opt-in SSP-RK3 subcell floor. Existing hard triggers retain precedence.

    The local area range is a sensor, not an invariant-domain guarantee.
    Explicit blended_rhs/entropy_residual still take the supplied weights.
    """

    def __init__(self, *args, gain=0.5, pressure_guard=True, **kwargs):
        super().__init__(*args, **kwargs)
        if not np.isfinite(gain) or gain < 0:
            raise ValueError("gain must be finite and nonnegative")
        self.gain = gain
        self.pressure_guard = pressure_guard
        self.matched = (self.k[:, -1] == np.roll(self.k[:, 0], -1)) & (
            self.r[:, -1] == np.roll(self.r[:, 0], -1)
        )
        if not self.periodic:
            self.matched[-1] = False

    def floor_weights(self, state, t):
        """Use a face jump only across matched materials and pressure traces."""
        a = state[0]
        if not self.gain:
            return np.zeros(self.m.n)
        e = self.fields(t)[2]
        left = e[:, -1]
        right = np.roll(e[:, 0], -1)
        mask = self.matched & (
            abs(left - right) <= 64 * np.finfo(float).eps * (1 + abs(left) + abs(right))
        )
        mean = a @ (self.m.w / 2)
        prev = np.where(np.roll(mask, 1), np.roll(mean, 1), mean)
        nxt = np.where(mask, np.roll(mean, -1), mean)
        hi = np.maximum(np.maximum(prev, nxt), mean)
        lo = np.minimum(np.minimum(prev, nxt), mean)
        mx = a.max(axis=1)
        mn = a.min(axis=1)
        tol = 1.0e-13 * mean
        over = (mx - hi) / np.maximum(mx - mean + tol, tol)
        under = (lo - mn) / np.maximum(mean - mn + tol, tol)
        fraction = np.maximum(over, under).clip(0, 1)
        jump = np.where(mask, abs(a[:, -1] - np.roll(a[:, 0], -1)), 0.0)
        diff = np.maximum(jump, np.roll(jump, 1))
        ratio = np.minimum(1.0, diff / (mx - mn + tol))
        beta = fraction * np.minimum(1.0, self.gain * ratio**2)
        if not self.pressure_guard or not beta.any():
            return beta
        # Do not turn small oscillations into a discrete source imbalance
        # in regions dominated by the imposed pressure gradient.
        k, r = self.k[:, 0], self.r[:, 0]
        dp = wall(mx, k, r) - wall(mn, k, r)
        de = np.ptp(e, axis=1)
        return beta * np.divide(
            np.maximum(dp - de, 0.0), dp, out=np.zeros_like(dp), where=dp > 0.0
        )

    def stage(self, initial, u, t, dt, rk, forced):
        if not np.all((np.asarray(forced) >= 0) & (np.asarray(forced) <= 1)):
            raise ValueError("invalid forced blend")
        return super().stage(
            initial, u, t, dt, rk, np.maximum(forced, self.floor_weights(u, t))
        )
