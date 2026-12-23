"""Independent checks of the frictionless WB-GHR-HLL comparison."""
import numpy as np
import pytest
from collapsible_wb.contact82 import ContactFV, hll, project
from collapsible_wb.physics import flux,head,c2
from collapsible_wb.exact_riemann import Exact,Side

L,R=(1.,1.,0.),(.6,.8,.1)

def test_hll_equal_and_upwind():
    x=np.array([1.,.2])
    np.testing.assert_allclose(hll(x,x,1.,1.),flux(*x,1.,1.))
    for sign in [-1,1]:
        a,b=np.array([1.,sign*10]),np.array([.9,sign*8])
        np.testing.assert_allclose(hll(a,b,1.,1.),flux(*(a if sign>0 else b),1.,1.))

@pytest.mark.parametrize("q",[-.2,0.,.2])
def test_material_equilibrium(q):
    x=np.array([.95,q])
    y=project(x,L,R)
    assert abs(head(*y,*R)-head(*x,*L))<1e-13
    u=np.stack([x,y],1).repeat(12,axis=1)
    solver=ContactFV(24,L,R)
    v=solver.advance(u,.04)
    assert np.max(abs(v-u))<1e-13
    assert abs(solver.net[1]-.04*q)<1e-14

def test_first_residual_hll_and_mass():
    x,y=np.array([.8,.5]),np.array([.65,.3])
    u=np.stack([x,y],1).repeat(8,axis=1)
    d,f=ContactFV(16,L,R).residual(u)
    X=project(x,L,R)
    sl=X[1]/X[0]-np.sqrt(c2(X[0],*R[:2]))
    sr=y[1]/y[0]+np.sqrt(c2(y[0],*R[:2]))
    star=(sr*flux(*X,*R[:2])-sl*flux(*y,*R[:2])+sl*sr*(y-X))/(sr-sl)
    np.testing.assert_allclose(d[:,7]/16,flux(*X,*R[:2])-star,atol=1e-14)
    np.testing.assert_allclose(d[:,8]/16,star-flux(*y,*R[:2]),atol=1e-14)
    assert abs(d[0].mean()-x[1]+y[1])<1e-14
    assert abs(f[1]-star[0])<1e-14

def test_shared_bins_and_reference(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    from run_phase82 import exact_cells,dg_cells,T
    sol=Exact(Side(.8,.625,*L),Side(.65,.3/.65,*R))
    fine=exact_cells(sol,96)
    coarse=exact_cells(sol,48)
    np.testing.assert_allclose(fine.reshape(2,48,2).mean(-1),coarse,atol=1e-14)
    assert abs(coarse[0,:24].mean()/2-.4-T*(.5-sol.stars[0][1]))<1e-14
    u=np.array([[[1.,0.,1.]],[[1.,1.,1.]]])
    np.testing.assert_allclose(dg_cells(u),[[13/27,1/27,13/27],[1,1,1]],atol=1e-15)
