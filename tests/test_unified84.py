from pathlib import Path
import pytest
import numpy as np
from collapsible_wb.unified84 import UnifiedDG
from collapsible_wb.lgl_sbp import Mesh
from collapsible_wb.physics import invert
from collapsible_wb.smooth73 import SmoothDG

@pytest.fixture
def trial(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import local84
    return local84

@pytest.mark.parametrize("p",[1,2,3])
def test_cancelled_load(trial,p):
    for alpha in (0.,.5,1.):
        r=trial.balance(p,alpha)
        assert r['E']<1e-14 and r['scale']>.1 and r['old']>1.e-5
        assert max(r['new'],r['A'],r['Q'],abs(r['mass']))<1e-13 and r['retries']==0
    for s in trial.perturb(p):
        assert s['entropy']<1.e-13
        assert 0<s['response']<20*s['amplitude']

def test_saturation(trial):
    from switch84 import sweep
    for row in sweep():
        assert row['entropy']<1e-13
        if row['offset']>0:
            assert row['weight']==row['excess']==0
        else:
            assert 0<row['weight']<=4*(1-row['ratio'])**2*(1+1e-9)
            assert row['excess']<50*row['offset']**2

@pytest.mark.parametrize("p",[1,2,3])
def test_contraction_and_momentum(trial,p):
    for r in trial.contraction(p):
        assert abs(r['mass'])<1e-13 and r['entropy']<1e-13
    for r in trial.momentum(p):
        assert r['weight']==0 and 0<r['scaled']<.13

@pytest.mark.parametrize('sup',[False,True])
def test_multi_element_balance(sup):
    m=Mesh(5,2)
    x=m.x
    k=1+.03*x
    r=1+.04*x
    e=.08*x
    a=invert(.8,.6,k,r,e,sup)
    u=np.stack((a,np.full_like(a,.6)))
    op=UnifiedDG(m,k,r,lambda t:e+.2*np.sin(t),periodic=False)
    for t in (0.,.25,1.):
        rate,_=op.blended_rhs(u,t,np.linspace(0.,1.,m.n))
        assert abs(rate).max()<1e-11

def test_constant_wall_replay():
    m=Mesh(4,2)
    x=m.x
    u=np.stack([1+.1*x,.2+x])
    args=(m,1.,1.,lambda t:.1*np.sin(x))
    assert np.array_equal(UnifiedDG(*args).blended_rhs(u,0,.5)[0],
                          SmoothDG(*args).blended_rhs(u,0,.5)[0])
