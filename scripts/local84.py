"""Zero-span reproducer, perturbations and an independent contraction of the blended RHS."""
from pathlib import Path
import csv
import numpy as np
from collapsible_wb.lgl_sbp import Mesh
from collapsible_wb.unified84 import UnifiedDG
from collapsible_wb.smooth73 import SmoothDG
from collapsible_wb.physics import head,wall,c2,potential
from collapsible_wb.mms import manufactured
OUT=Path(__file__).resolve().parents[1]/'results/phase84'

def save(name,rows):
    rows=list(rows)
    with (OUT/(name+'.csv')).open('w') as f:
        writer=csv.DictWriter(f,rows[0])
        writer.writeheader()
        writer.writerows(rows)

def example(p,cls=UnifiedDG,n=1):
    m=Mesh(n,p)
    a=np.array({1:[.99,1.01],2:[1.01,.995,1.01],3:[.99,.99,1.01,1.01]}[p])
    a=np.array([a if j%2==0 else a[::-1] for j in range(n)])
    r=np.where(a<1,2.,1.)
    k=(.4997-.5/a**2)/(wall(a,1.,r)-wall(1.,1.,r))
    e=-wall(1.,k,r)
    assert np.min(a*a*c2(a,k,r))>1
    u=np.stack((a,np.ones_like(a)))
    return cls(m,k,r,lambda t:e+.01*np.sin(2*np.pi*t),periodic=False),u

def balance(p,alpha):
    old,x=example(p,SmoothDG)
    op,u=example(p)
    field=op.fields(0)
    E,R,D=op.scales(u,field)
    before=old.blended_rhs(x,0,alpha)[0]
    after=op.blended_rhs(u,0,alpha)[0]
    z=op.advance(u,0.,1.,force=alpha,cfl=.27)
    a,q=np.max(abs(z.u-u),axis=(1,2))
    return dict(p=p,alpha=alpha,E=E[0],scale=R[0],defect=D[0],
                old=max(abs(before.ravel())),new=max(abs(after.ravel())),
                A=a,Q=q,mass=z.mass_error,retries=z.retries)

def perturb(p):
    op,u=example(p)
    # Compare to the exact split response and check both sides of D=scale.
    for sign in (-1,1):
        for j in range(2,13,2):
            v=u.copy()
            v[1,0,0]+=sign*10.**-j
            f=op.fields(0)
            raw=op.volume(v,f,None)
            rate=op.blended_rhs(v,0,0.)[0]
            E,R,D=op.scales(v,f)
            yield dict(p=p,sign=sign,amplitude=10.**-j,weight=op.weight(v,f,None)[0],
                       E=E[0],scale=R[0],D=D[0],response=np.max(abs(rate)),
                       volume=np.max(abs(raw)),entropy=op.entropy_residual(v,0,.5))

def contraction(p):
    rng=np.random.default_rng(8400+p)
    m=Mesh(6,p)
    k,r=1+.07*np.sin(2*np.pi*m.x),1+.05*np.cos(2*np.pi*m.x)
    op=UnifiedDG(m,k,r,lambda t:.12*np.sin(6*m.x+2*t),gamma=.05)
    for scale in [1.e-5,.01,.25]:
        for j in range(10):
            t=.1*j
            a=1+scale*rng.uniform(-1,1,m.x.shape)
            q=.2+scale*rng.uniform(-1,1,m.x.shape)
            u=np.stack((a,q))
            for alpha in (0.,.5,1.,rng.random(m.n)):
                rate,b=op.blended_rhs(u,t,alpha)
                v=q/a
                H=head(a,q,*op.fields(t))
                entropy=m.integral((H-v*v)*rate[0]+v*rate[1]+.05*v*v)
                yield dict(p=p,scale=scale,sample=j,alpha=np.mean(alpha),entropy=entropy,
                           mass=m.integral(rate[0])-b)

def momentum(p):
    # A material gradient independent of h, with a finite jump across one cell.
    for n in (16,32,64,128,256,512):
        m=Mesh(n,p)
        x=m.x
        op=UnifiedDG(m,1+.2*x,1+.04*x,lambda t:.1*x,periodic=False)
        a=np.where(m.z<0,.75,1.08)[None,:]
        q=np.full_like(a,.45)
        f=tuple(y[:1] for y in op.fields(0.))
        u=np.stack((a,q))
        jump=np.diff((q*q/a+potential(a,*f[:2]))[0,[0,-1]])[0]
        for low in [False,True]:
            v=op.volume(u,f,None,low)
            gap=abs(-v[1,0]@m.weights-jump)
            yield dict(p=p,n=n,low=int(low),weight=op.weight(u,f,None)[0],gap=gap,scaled=n*gap)

def mms(n):
    m=Mesh(n,2)
    model,exact=manufactured(m)
    d=UnifiedDG(m,model.k,model.r,model.pressure,gamma=model.gamma,source=model.source)
    z=d.advance(exact(0),0,.08,cfl=.27)
    A,Q=np.sqrt(m.integral((z.u-exact(.08))**2))
    return dict(n=n,A=A,Q=Q,retries=z.retries)

if __name__=='__main__':
    save('balance',(balance(p,a) for p in (1,2,3) for a in (0.,.5,1.)))
    for f in (perturb,contraction,momentum):
        save(f.__name__,(row for p in (1,2,3) for row in f(p)))
    save('mms',map(mms,(8,16,32,64)))
