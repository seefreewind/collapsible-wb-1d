"""Conservative nodal scaling and jump-triggered perturbation damping."""

import numpy as np


def positive(U, w, floor=1e-12):
    if not np.isfinite(U).all():
        raise FloatingPointError("nonfinite stage")
    low = U[0].min(axis=1)
    if low.min() >= floor:
        return U
    mean = (U @ w) / w.sum()
    if np.any(mean[0] <= floor):
        raise FloatingPointError("inadmissible mean")
    theta = np.divide(
        mean[0] - floor, mean[0] - low, out=np.ones_like(low), where=low < floor
    )
    theta = np.where(low < floor, theta * (1 - 8 * np.finfo(float).eps), 1.0)
    V = mean[..., None] + theta[:, None] * (U - mean[..., None])
    if V[0].min() < floor:
        raise FloatingPointError("scaling roundoff")
    return V


def damp(U, w, reference=0.0, threshold=0.15, periodic=True):
    v = U - reference
    jump = abs(v[0, :, -1] - np.roll(v[0, :, 0], -1))
    jump /= np.maximum(U[0, :, -1], np.roll(U[0, :, 0], -1))
    if not periodic:
        jump[-1] = 0
    flag = np.maximum(jump, np.roll(jump, 1)) > threshold
    return np.where(flag[None, :, None], reference + (v @ w)[..., None] / w.sum(), U)


def mean_step_limit(area, area_rhs, weights, floor, safety=0.9):
    """Bound a forward Euler substep using its actual conservative area RHS."""
    scale = np.sum(weights)
    mean = (area @ weights) / scale
    rate = (area_rhs @ weights) / scale
    if not np.isfinite(mean).all() or not np.isfinite(rate).all() or np.any(mean < floor):
        raise FloatingPointError("invalid cell mean or mass residual")
    draining = rate < 0
    if not draining.any():
        return np.inf
    return safety * np.min((mean[draining] - floor) / -rate[draining])


class MeanStepRejected(FloatingPointError):
    """The provisional step exceeds the bound at an Euler evaluation."""
