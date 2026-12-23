"""Opt-in p=2 retinal kernel with online Phase 63 subcells."""

import ctypes as ct
import hashlib
import os
import subprocess
from functools import lru_cache
from pathlib import Path
from types import FunctionType

import numpy as np
from . import ophthalmic_crv as eye


@lru_cache(None)
def library():
    src = Path(__file__).with_name("crv66.cpp")
    digest = hashlib.sha256(
        b"".join(
            p.read_bytes()
            for p in [src, src.with_suffix(".hpp"), src.with_name("roe.hpp")]
        )
    ).hexdigest()
    folder = Path.cwd() / ".native"
    folder.mkdir(exist_ok=True)
    so = folder / f"eye66_{digest[:16]}.so"
    if not so.exists():
        tmp = so.with_suffix(f".{os.getpid()}.so")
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
        tmp.replace(so)
    lib = ct.CDLL(str(so))
    lib.integrate66.argtypes = eye.kernel().argtypes
    lib.face65.argtypes = [lib.integrate66.argtypes[-1]] * 3
    lib.flag66.argtypes = [lib.integrate66.argtypes[-1]] * 2 + [ct.c_int]
    return lib


def run(cfg=eye.Eye(), cycles=3, refine=1, samples=96, *, mode="balanced"):
    if not cfg.wb or cfg.flux != "roe_es":
        raise ValueError("Phase 66 requires the well-balanced Roe-ES base operator")
    stats = np.zeros(7)

    def invoke(*args):
        mode_id = {"raw": 0, "normalized": 1, "balanced": 2}[mode]
        config = np.append(args[3], float(mode_id))
        status = library().integrate66(*args[:3], config, *args[4:-1], stats)
        args[-1][:] = stats[:4]
        return status

    # Reuse the frozen Python problem setup with private globals per call.
    setup = FunctionType(eye.run.__code__, dict(vars(eye), kernel=lambda: invoke))
    result = setup(cfg, cycles, refine, samples)
    result.stats = stats
    return result


def flags(u, k, r, e, mode="balanced"):
    """Element masks for LGL arrays; H and Q are inviscid equilibrium variables."""
    from .physics import head, c2

    a, q = u
    c = np.sqrt(c2(a, k, r))
    fast = (abs(q / a) > 0.85 * c).any(axis=1)
    z = a if mode == "raw" else a / r
    spread = np.ptp(z, axis=1) > 0.17 * z.max(axis=1)
    if mode in ("raw", "normalized"):
        return fast | spread
    if mode != "balanced":
        raise ValueError(mode)
    if not spread.any():
        return fast
    dh = np.ptp(head(a, q, k, r, e), axis=1)
    dq = np.ptp(q, axis=1)
    return fast | (
        spread & ((dh > 0.17 * c.min(axis=1) ** 2) | (dq > 0.17 * (a * c).min(axis=1)))
    )
