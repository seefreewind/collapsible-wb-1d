"""SI reference scales. Public conversion methods use medical units."""

from dataclasses import dataclass
import numpy as np

MMHG = 133.322387415
UL_MIN = 1e-9 / 60


@dataclass(frozen=True)
class Scales:
    length_um: float
    radius_um: float
    pressure_mmhg: float
    rho: float = 1060.0

    def __post_init__(self):
        if any(not np.isfinite(x) or x <= 0 for x in vars(self).values()):
            raise ValueError("positive finite reference scales required")

    @property
    def speed(self):
        return np.sqrt(self.pressure_mmhg * MMHG / self.rho)

    @property
    def units(self):
        area = np.pi * self.radius_um**2
        return dict(
            um=self.length_um,
            um2=area,
            mmHg=self.pressure_mmhg,
            uL_min=area * 1e-12 * self.speed / UL_MIN,
            s=self.length_um * 1e-6 / self.speed,
            m_s=self.speed,
        )

    def nondim(self, value, unit):
        return np.asarray(value) / self.units[unit]

    def dimensional(self, value, unit):
        return np.asarray(value) * self.units[unit]
