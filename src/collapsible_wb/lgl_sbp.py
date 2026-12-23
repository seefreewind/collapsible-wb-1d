"""Reference LGL operators and uniform elements on [0,1]."""

from dataclasses import dataclass
import numpy as np
from numpy.polynomial.legendre import Legendre


def lgl(p):
    if p not in (1, 2, 3):
        raise ValueError("supported degrees: 1,2,3")
    P = Legendre.basis(p)
    z = np.array(
        {
            1: [-1.0, 1.0],
            2: [-1.0, 0.0, 1.0],
            3: [-1.0, -1 / np.sqrt(5), 1 / np.sqrt(5), 1.0],
        }[p]
    )
    v = P(z)
    w = 2 / (p * (p + 1) * v**2)
    D = v[:, None] / v[None, :] / (z[:, None] - z[None, :] + np.eye(p + 1))
    np.fill_diagonal(D, 0.0)
    D -= np.diag(D.sum(axis=1))
    return z, w, D


@dataclass
class Mesh:
    n: int
    p: int

    def __post_init__(self):
        self.z, self.w, self.D = lgl(self.p)
        self.x = (np.arange(self.n)[:, None] + (self.z + 1) / 2) / self.n
        self.weights = self.w / (2 * self.n)
        self.dxop = 2 * self.n * self.D

    def integral(self, f):
        return np.sum(f * self.weights, axis=(-2, -1))
