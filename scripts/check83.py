"""Algebraic witnesses for the two local propositions and a WB scope control."""
import csv
from itertools import product
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from collapsible_wb.physics import wall,head,invert,c2,potential
from collapsible_wb.material_flux import reconstructed,physical_production,entropy_checked_ghr
from collapsible_wb.lgl_sbp import lgl
from collapsible_wb.smooth73 import smooth_pair

def contact():
    L,R=(1.,1.,0.),(.6,.8,.1)
    x=np.array([.95,.2])
    a=invert(head(*x,*L),x[1],*R)
    u=x[1]/a
    c=np.sqrt(c2(a,*R[:2]))
    v=x[1]/x[0]
    lam=u-c
    derivative=lam*(v-u)*(-v-c)
    for i in range(2,9):
        for sign in [-1,1]:
            t=sign*10.**-i
            y=np.array([a,x[1]])+t*np.array([1,lam])
            l,r,ok=reconstructed(x,y,L,R)
            raw=physical_production(x,y,L,R,l,r)
            hat=physical_production(np.array([a,x[1]]),y,R,R,l,r)
            _,_,fixed,w=entropy_checked_ghr(x,y,L,R)
            assert ok and hat>=-1e-14 and fixed>=-1e-14
            if i>=5:
                assert raw*t<0 and abs(raw/t-derivative)<20*abs(t)+1e-8
            yield dict(t=t,kL=L[0],rL=L[1],eL=L[2],kR=R[0],rR=R[1],eR=R[2],
                       A_L=x[0],Q_L=x[1],A_R=y[0],Q_R=y[1],projected=a,raw=raw,projected_loss=hat,corrected=fixed,
                       fraction=w,quotient=raw/t,limit=derivative)

def jumps():
    for a,b in [(.75,1.08),(.008,.014),(.6,.64),(1.02,1.3)]:
        q2=(potential(b,1,1)-potential(a,1,1))/(1/a-1/b)
        lo,hi=1/b,1/a
        def g(z):
            return 10*z**-12+1.5*z**-.5
        integral=quad(lambda z:(z-.5*(lo+hi))*g(z),lo,hi,epsabs=1e-14)[0]
        exact=.5*(a+b)*integral
        assert a*a*c2(a,1,1)<q2<b*b*c2(b,1,1) and exact<0
        for p in (1,2,3):
            z,w,D=lgl(p)
            for mid in product((0,1),repeat=p-1):
                mask=(0,*mid,1)
                areas=np.where(mask,b,a)
                for h in (1/32,1/512):
                    H=head(areas,np.sqrt(q2),1.,1.,.1*h*(z+1)/2)
                    residual=w@(areas*(D@H-.1*h/2))
                    assert abs(residual-exact)<1e-12
                    yield dict(a=a,b=b,p=p,K=1.,A0=1.,epsilon=.1,q=np.sqrt(q2),pattern=''.join(map(str,mask)),h=h,
                               direct=residual,integral=exact,error=abs(residual-exact))

def scope():
    a=np.array([.99,1.01])
    r=np.array([2.,1.])
    k=(.4997-.5/a**2)/(wall(a,1.,r)-wall(1.,1.,r))
    e=-wall(1.,k,r)
    x,y=np.array([a[0],1.]),np.array([a[1],1.])
    dl,dr=smooth_pair(x,y,(k[0],r[0],e[0]),(k[1],r[1],e[1]))
    H=head(a,1.,k,r,e)
    E=np.ptp(wall(1.,k,r)+e)
    assert E==0 and np.ptp(H)<1e-14 and min(a*a*c2(a,k,r))>1
    assert abs(dl[0]+dr[0])<1e-14 and abs(dl[0])>1e-5
    yield dict(a=a[0],b=a[1],q=1.,r1=r[0],r2=r[1],e1=e[0],e2=e[1],
               M1=1/(a[0]*np.sqrt(c2(a[0],k[0],r[0]))),M2=1/(a[1]*np.sqrt(c2(a[1],k[1],r[1]))),
               k1=k[0],k2=k[1],E=E,head_gap=np.ptp(H),flux=1+dl[0])

if __name__=='__main__':
    out=Path(__file__).resolve().parents[1]/'results/phase83'
    out.mkdir(exist_ok=True,parents=True)
    for f in (contact,jumps,scope):
        rows=list(f())
        with (out/(f.__name__+'.csv')).open('w') as file:
            writer=csv.DictWriter(file,rows[0])
            writer.writeheader()
            writer.writerows(rows)
