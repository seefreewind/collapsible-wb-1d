"""Regression tests for the physical pressure jump at a material face."""
from pathlib import Path
import subprocess

import numpy as np
import pytest

from collapsible_wb.adaptive70 import AdaptiveDG
from collapsible_wb.lgl_sbp import Mesh
from collapsible_wb.solver_dg import DG
from collapsible_wb.sonic_path import SonicPathDG
from collapsible_wb.subcell_blend import BlendDG


def face(p, r, q=1., cls=DG, marked=False, flux="ghr_es"):
    u = np.ones((2, 2, 2))
    u[1] = q
    model = cls(Mesh(2, 1), 1., 1., lambda t: np.array([[p, p], [r, r]]),
                periodic=False, material_flux=flux)
    if marked:
        model.shock_cells = np.array([True, False])
    l, b, d = model.faces(u, model.fields(0))
    # Independent contraction for equal (A,Q)=(1,q), including the mass flux.
    physical = -(r-p)*(q+l[0, 0]) + q*((l[1, 0]-q*l[0, 0]) + (b[1, 0]-q*b[0, 0]))
    assert abs(physical-d) <= 8*np.finfo(float).eps*abs(r-p)*(1+abs(q))
    assert physical >= -8*np.finfo(float).eps*abs(r-p)*(1+abs(q))
    assert l[0, 0] == -b[0, 0]
    return np.r_[l[:, 0], b[:, 0], d]


@pytest.mark.parametrize("cls,marked", [(DG, False), (SonicPathDG, False),
                                       (BlendDG, False), (SonicPathDG, True)])
def test_pressure_datum(cls, marked):
    for p, delta in [(0., 1e-14), (1e8, 1e-6), (1., np.spacing(1.))]:
        for q in (1., -1.):
            r = p + q*delta
            trace = face(p, r, q, cls, marked)
            assert np.any(trace[:4])
            np.testing.assert_array_equal(trace, face(0., r-p, q, cls, marked))
    assert not face(1e8, 1e8, 1., cls, marked).any()


def test_path_selection_and_periodic_stage():
    dp = 1e-14
    expected = face(0., dp, flux="path")
    np.testing.assert_array_equal(face(0., dp, cls=SonicPathDG, flux="path"), expected)
    m = DG(Mesh(2, 1), 1., 1., lambda t: np.array([[0., 0.], [dp*t, dp*t]]),
           periodic=True, material_flux="path")
    u = np.ones((2, 2, 2))
    for t in (0., 1., 0.):
        l, r, d = m.faces(u, m.fields(t))
        np.testing.assert_array_equal(l[:, 0], t*expected[:2])
        np.testing.assert_array_equal(l[:, 1], -l[:, 0])
        assert d == 2*t*expected[-1]
        assert abs(m.m.integral(m.rhs(u, t)[0][0])) < 1e-28


def sensor(p, r):
    u = np.ones((2, 3, 3))
    u[1] = 0.
    u[0, 1, -1] = 1.1
    m = AdaptiveDG(Mesh(3, 2), 1., 1., lambda t: np.array([[p], [p], [r]]),
                   periodic=False)
    return m.floor_weights(u, 0)[1]


def test_exact_sensor():
    for p in (0., 1., 1e8):
        assert sensor(p, p) > 0
        assert sensor(p, np.nextafter(p, np.inf)) == 0


def test_cpp_pressure_face(tmp_path):
    # Build against the actual headers, without using a cached shared library.
    root = Path(__file__).resolve().parents[1]/"src"/"collapsible_wb"
    src = tmp_path/"check.cpp"
    src.write_text(r"""
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
using namespace std;
struct Pair { double a,q; };
struct Node { double r,k,w,invh; };
struct Data { double p,u,h,f,s,c; };
#include "roe.hpp"
#include "crv66.hpp"
#if __has_include("volume73.hpp")
#include "volume73.hpp"
#endif
int main(){
    double p,r;
    while(scanf("%lf%lf",&p,&r)==2){
        Pair y[9]; for(auto& a:y)a={1.,0.};
        y[5].a=1.1;
        double c[24]={};
        auto mat=[&](int i){return Material{1.,1.,i<6?p:r};};
        auto f=ghr({1.,1.},{1.,1.},mat(5),mat(6));
        auto t=f.fluctuations;
        printf("%.17g %.17g %.17g %.17g %.17g",t.l.a,t.l.q,t.r.a,t.r.q,f.loss);
#if __has_include("volume73.hpp")
        printf(" %.17g",vol72::floor72(3,9,y,c,mat));
#endif
        puts("");
    }
}
""")
    exe = tmp_path/"check"
    subprocess.run(["c++", "-std=c++17", "-I", str(root), str(src), "-o", str(exe)], check=True)
    cases = [(0., 1e-14), (1e8, 1e8+1e-6), (1., 1.), (0., (1e8+1e-6)-1e8)]
    rows = subprocess.check_output([str(exe)], text=True,
                                   input="".join(f"{p} {r}\n" for p, r in cases))
    data = np.array([np.fromstring(line, sep=" ") for line in rows.splitlines()])
    np.testing.assert_array_equal(data[1], data[-1])
    for row, (p, r) in zip(data, cases):
        np.testing.assert_allclose(row[:5], face(p, r), rtol=0., atol=1e-13)
        if r != p:
            assert np.any(row[:4]) and row[4] >= -1e-28
        if (root/"volume73.hpp").exists():
            assert row[5] == pytest.approx(sensor(p, r), abs=1e-15)
