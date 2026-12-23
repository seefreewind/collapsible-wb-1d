"""Dimensionless p=2 retinal circulation. Public configuration is in medical units."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import hashlib, os, subprocess, sys, time
import numpy as np
from .nondim import Scales
from .physics import invert, c2, wall


@lru_cache(None)
def kernel():
    src = Path(__file__).with_name("crv_kernel.cpp")
    folder = Path.cwd() / ".native"
    folder.mkdir(exist_ok=True)
    lib = folder / (
        "crv_"
        + hashlib.sha256(
            src.read_bytes() + src.with_name("roe.hpp").read_bytes()
        ).hexdigest()[:16]
        + ".so"
    )
    if not lib.exists():
        tmp = lib.with_suffix("." + str(os.getpid()) + ".so")
        subprocess.run(
            [
                "clang++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=fast",
                "-fno-math-errno",
                "-fPIC",
                "-shared",
                str(src),
                "-o",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(lib)
    library = ct.CDLL(str(lib))
    fun = library.integrate
    fun.library = library
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    fun.argtypes = [ct.c_int, ct.c_int, arr, arr, arr, ct.c_int, ct.c_int, arr, arr]
    fun.restype = ct.c_int
    return fun


@dataclass(frozen=True)
class Eye:
    period: float = 0.8
    iop: float = 15.0
    icp: float = 10.0
    iop_amp: float = 1.1
    icp_amp: float = 0.55
    lag: float = 0.65
    arterial: float = 58.0
    pulse: float = 8.0
    pv: float = 12.0
    ra: float = 0.92
    rv: float = 0.23
    compliance: float = 0.004
    viscosity: float = 0.0035
    radius: float = 100.0
    stiffness: float = 0.65
    stenosis: float = 0.0
    throat: float = 0.0
    lengths: tuple = (2.0, 0.4, 3.0)
    cells: tuple = (8, 6, 12)
    cra: bool = False
    wb: bool = True
    flux: str = "roe_es"
    transmission: float = 0.0
    cfl: float = 0.54

    @property
    def scales(self):
        return Scales(1000.0, self.radius, 1.0)

    def grid(self, refine):
        if (
            not isinstance(refine, int)
            or refine < 1
            or len(self.cells) != 3
            or len(self.lengths) != 3
            or not all(isinstance(x, int) and x > 0 for x in self.cells)
            or min(self.lengths) <= 0
            or not 0 <= self.throat <= 1
            or (self.throat and (refine * self.cells[1]) % 2)
            or not 0 <= self.stenosis < 1
            or min(
                self.period, self.stiffness, self.compliance, self.ra, self.rv, self.cfl
            )
            <= 0
            or self.viscosity < 0
        ):
            raise ValueError("invalid vessel or load")
        x = []
        inv = []
        for start, L, n in zip(
            np.cumsum((0.0, *self.lengths)), self.lengths, self.cells
        ):
            edges = np.linspace(start, start + L, refine * n + 1)
            x.extend(
                np.stack(
                    [edges[:-1], (edges[1:] + edges[:-1]) / 2, edges[1:]], axis=1
                ).ravel()
            )
            inv.extend([refine * n / L] * (3 * refine * n))
        x = np.array(x)
        z = np.clip((x - self.lengths[0]) / self.lengths[1], 0, 1)
        w = 1 - z * z * (3 - 2 * z)
        collar = np.sin(np.pi * z) ** 2
        r = 1 - self.stenosis * collar
        return x, np.column_stack((r, self.stiffness * (1 + 0.15 * collar), w, inv))


@dataclass
class Output:
    cfg: Eye
    x: np.ndarray
    grid: np.ndarray
    raw: np.ndarray
    stats: np.ndarray
    seconds: float
    samples: int

    @property
    def A(self):
        return self.raw[:, 10 : 10 + self.x.size]

    @property
    def Q(self):
        return self.raw[:, 10 + self.x.size : -8]

    @property
    def balance(self):
        weights = np.tile([1.0, 4.0, 1.0], self.x.size // 3) / (6 * self.grid[:, 3])
        stored = (
            self.A @ weights
            + self.raw[:, 4] * self.cfg.compliance / self.cfg.scales.units["um2"] * 1e6
        )
        return stored - stored[0] - self.raw[:, 7]

    @property
    def trace(self):
        s = self.cfg.scales.units
        i = np.argmin(abs(self.x - self.cfg.lengths[0]))
        a = self.A[:, i]
        r, k = self.grid[:, :2].T
        return np.column_stack(
            (
                self.raw[:, 0] * s["s"],
                self.raw[:, 1:5],
                self.raw[:, 5:7] * s["uL_min"],
                2 * self.cfg.radius * np.sqrt(a),
                wall(a, k[i], r[i]),
                (self.A / r).min(axis=1),
                np.max(abs(self.Q / self.A) / np.sqrt(c2(self.A, k, r)), axis=1),
                self.balance,
                self.raw[:, -8] * s["uL_min"],
                self.raw[:, -7:-5],
            )
        )

    @property
    def budget(self):
        # dE/dt minus integral A pe_t, boundary supply, drag, faces, nodes
        return self.raw[:, -5:]

    def metrics(self):
        n = self.samples
        data = self.trace
        y = data[-n:]
        d = y[:, 7]
        phase = np.angle(np.fft.rfft(y[:, 2])[1] * np.conj(np.fft.rfft(d)[1]), deg=True)
        err = np.nan
        if len(data) > 2 * n:
            err = np.max(abs(self.A[-n:] - self.A[-2 * n : -n])) / np.max(self.A[-n:])
        return dict(
            mean_Q=y[:, 6].mean(),
            mean_D=d.mean(),
            svp_pct=100 * np.ptp(d) / d.mean(),
            lag_deg=phase,
            tlpg_lag_deg=np.angle(
                np.fft.rfft(y[:, 2] - y[:, 3])[1] * np.conj(np.fft.rfft(d)[1]), deg=True
            ),
            mean_face_loss=self.budget[-n:, 3].mean(),
            mean_node_loss=self.budget[-n:, 4].mean(),
            budget_max=abs(self.budget[-n:] @ np.array([1, -1, 1, 1, 1])).max(),
            min_tm=y[:, 8].min(),
            max_tm=y[:, 8].max(),
            min_alpha=y[:, 9].min(),
            max_mach=y[:, 10].max(),
            cycle_error=err,
            balance=abs(data[:, 11]).max(),
            steps=int(self.stats[0]),
            choked_fraction=y[:, -1].mean(),
            throat_mach=y[:, -2].max(),
            stage_min=self.stats[1],
            stage_mach=self.stats[2],
            dt_us=self.stats[3] * self.cfg.scales.units["s"] * 1e6,
            seconds=self.seconds,
        )


def run(cfg=Eye(), cycles=3, refine=1, samples=96):
    if (
        not isinstance(cycles, int)
        or cycles < 1
        or not isinstance(samples, int)
        or samples < 8
    ):
        raise ValueError("positive whole cycles and at least eight samples required")
    x, g = cfg.grid(refine)
    sc = cfg.scales
    ts = sc.units["s"]
    qs = sc.units["uL_min"]
    gamma = 8 * cfg.viscosity * ts / (sc.rho * (cfg.radius * 1e-6) ** 2)
    C = cfg.compliance * 1e6 / sc.units["um2"]
    c = np.array(
        [
            cfg.period / ts,
            cfg.iop,
            cfg.icp,
            cfg.iop_amp,
            cfg.icp_amp,
            cfg.lag,
            cfg.arterial,
            cfg.pulse,
            cfg.pv,
            cfg.ra * qs,
            cfg.rv * qs,
            C,
            gamma,
            cfg.cfl,
            5 / sc.speed,
            0.64,
            float(cfg.wb),
            cfg.throat,
            3 * refine * (cfg.cells[0] + cfg.cells[1] // 2),
            {"roe_es": 1, "llf": 0}[cfg.flux],
            3 * refine * cfg.cells[0],
            3 * refine * sum(cfg.cells[:2]),
            0,
            0,
            cfg.transmission,
        ]
    )
    if not np.isfinite(c).all():
        raise ValueError("nonfinite configuration")
    r, k, w, _ = g.T
    pe = w * cfg.iop + (1 - w) * (cfg.icp - cfg.icp_amp * np.sin(cfg.lag))
    p0 = max(cfg.iop + 0.3, cfg.pv + 2.0)
    q = (cfg.arterial - p0) / (c[9] + c[10])
    pressure = p0 + (cfg.pv - p0) * x / x[-1]
    a = invert(pressure, 0.0, k, r, pe)
    n = len(x)
    na = 24 if cfg.cra else 0
    y = np.zeros((n + 1 + na, 2))
    y[:n, 0] = a
    y[:n, 1] = q
    y[n, 0] = cfg.arterial - q * c[9]
    if na:
        y[n + 1 :] = [cfg.arterial, q]
    out = np.empty((samples * cycles + 1, 18 + 2 * n))
    stats = np.zeros(4)
    fn = kernel()
    t = time.perf_counter()
    status = fn(n, na, g, c, y, samples * cycles, samples, out, stats)
    if status or not np.isfinite(out).all():
        raise FloatingPointError(f"CRV step failed ({status})")
    return Output(cfg, x, g, out, stats, time.perf_counter() - t, samples)


def onset(pressures, amplitudes, threshold=10.0):
    """First upward crossing of a chosen fractional diameter excursion (%)."""
    p, a = np.asarray(pressures), np.asarray(amplitudes)
    if p.shape != a.shape or p.ndim != 1 or np.any(np.diff(p) <= 0):
        raise ValueError("ordered, paired sweep required")
    hits = np.flatnonzero((a[:-1] < threshold) & (a[1:] >= threshold))
    if not hits.size:
        return np.nan
    i = hits[0]
    return p[i] + (p[i + 1] - p[i]) * (threshold - a[i]) / (a[i + 1] - a[i])


def mechanism_cases():
    return {
        "normal": Eye(),
        "icp_fixed": Eye(iop_amp=1.5, icp_amp=3.5, lag=0.0),
        "icp_transmitted": Eye(iop_amp=1.5, icp_amp=3.5, lag=0.0, transmission=1.0),
        "iop_transmitted": Eye(transmission=1.0),
        "llf": Eye(flux="llf"),
    }


def shared_trace_loss(v):
    """Both dissipation operators on the same final-beat face states."""
    from .es_flux import variables, roe, ec
    from .physics import potential, flux

    edges = np.arange(3, len(v.x), 3)
    indices = np.cumsum(v.cfg.cells) * len(v.x) // sum(v.cfg.cells)
    mask = ~np.isin(edges, indices)
    if v.cfg.throat:
        mask &= edges != (indices[0] + indices[1]) // 2
    j = edges[mask]
    k, r = v.grid[j, 1], v.grid[j, 0]
    U = np.array([v.A[-v.samples :], v.Q[-v.samples :]])
    l, z = U[:, :, j - 1], U[:, :, j]
    dv = variables(z, k, r, 0) - variables(l, k, r, 0)

    def speed(x):
        return abs(x[1] / x[0]) + np.sqrt(c2(x[0], k, r))

    F = 0.5 * (
        flux(*l, k, r) + flux(*z, k, r) - np.maximum(speed(l), speed(z)) * (z - l)
    )
    return np.column_stack(
        (
            0.5 * (dv * roe(l, z, k, r)).sum(axis=(0, 2)),
            (dv * (ec(l, z, k, r) - F)).sum(axis=(0, 2)),
        )
    )
