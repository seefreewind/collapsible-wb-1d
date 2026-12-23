"""Independent material, interface, MMS and moving-shock tests."""
from pathlib import Path
import sys, csv, time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from collapsible_wb.smooth73 import SmoothDG
from collapsible_wb.sonic_path import SonicPathDG
from collapsible_wb.physics import potential,wall,c2,head,invert
from collapsible_wb.lgl_sbp import Mesh
from collapsible_wb.material_flux import reconstructed,physical_production,entropy_checked_ghr
from collapsible_wb.nodal71 import locate_front
from collapsible_wb.mms import manufactured
from concurrent.futures import ProcessPoolExecutor
from itertools import product
OUT=ROOT/'results/phase80'
OUT.mkdir(exist_ok=True)

def trial(job):
    n,kind,a,s,phase=job
    final=.04
    start=.5+phase/n
    m=Mesh(n,2)
    b=1.
    def mat(x):
        r=1+.045*np.sin(2*np.pi*x)
        k=(wall(b,1,1)-wall(a,1,1))/(wall(b,1,r)-wall(a,1,r))
        return k,r,-wall(a,k,r)
    k,r,e=mat(m.x)
    def rel(t):
        K,R,_=mat(start+s*t)
        return np.sqrt((potential(b,K,R)-potential(a,K,R))/(1/a-1/b))
    def src(t):
        return np.array([0.,rel(t+1.e-24j).imag/1.e-24])[:,None,None]
    def exact(t):
        f=np.clip((start+s*t)*n-np.arange(n),0.,1.)
        A=b+(a-b)*f
        return np.stack((A,rel(t)+s*A))
    t=np.linspace(0,final,81)
    K,R,_=mat(start+s*t)
    j=rel(t)
    assert np.all((j/a>np.sqrt(c2(a,K,R))) & (j/b<np.sqrt(c2(b,K,R))))
    assert np.min(j*(wall(a,K,R)-wall(b,K,R)+.5*j*j*(a**-2-b**-2)))>0
    cls=SmoothDG if kind=='smooth' else SonicPathDG
    kw={'gain':0.} if kind=='pair' else {}
    if kind=='pair': cls=SmoothDG
    op=cls(m,k,r,lambda t:e,source=src,periodic=False,**kw)
    u=np.repeat(exact(0)[:,:,None],3,axis=2)
    res=op.advance(u,0,final,cfl=.27)
    means=res.u@(m.w/2)
    A,Q=abs(means-exact(final)).mean(axis=1)
    pos=locate_front(means[0],np.linspace(0,1,n+1))
    v=means[0]-(a+b)*.5
    idx=np.flatnonzero((v[:-1]<=0)&(v[1:]>0))
    if len(idx)!=1: raise ValueError((job,len(idx)))
    i=idx[0]
    half=(i+.5-v[i]/(v[i+1]-v[i]))/n
    return dict(left=a,velocity=s,phase=phase,threshold=abs((half-start)/final-s),method=kind,n=n,A=A,Q=Q,position=pos,speed=(pos-start)/final,
                speed_error=abs((pos-start)/final-s),mass=res.mass_error,minimum=res.minimum,
                retries=res.retries,active=res.fv_cells)


if __name__=='__main__':
    fine="--fine" in sys.argv
    jobs=product((512,1024) if fine else (64,128,256),('split','pair','smooth'),(.9,.8),(-1.6,1.6),(0.,.25,.5))
    with ProcessPoolExecutor(5) as pool,(OUT/('fine.csv' if fine else 'shock.csv')).open('w') as f:
        for i,row in enumerate(pool.map(trial,jobs)):
            if i==0:
                w=csv.DictWriter(f,row)
                w.writeheader()
            w.writerow(row)
            f.flush()
