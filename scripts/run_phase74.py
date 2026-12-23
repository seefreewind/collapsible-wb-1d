"""Predefined contact suite. No fitting to reference fluxes."""
import csv,sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from collapsible_wb.interface74 import ImpedanceDG,impedance,incident_state
from collapsible_wb.smooth73 import SmoothDG
from collapsible_wb.material_flux import physical_production,reconstructed,entropy_checked_ghr,path_penalty
from collapsible_wb.exact_riemann import Side,Exact
from collapsible_wb.lgl_sbp import Mesh
from collapsible_wb.physics import c2,head,flux
from collapsible_wb.resonant import candidates
OUT=ROOT/'results/phase74'
OUT.mkdir(parents=True,exist_ok=True)
M=(1.,1.,0.)
N=(.6,.8,.1)
OLD=np.loadtxt(ROOT/'results/phase7/faces.csv',delimiter=',',skiprows=1)
def write(name,rows):
    with (OUT/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0])
        w.writeheader()
        w.writerows(rows)


def check_solution(sol):
    for side,(a,q),d in zip(sol.sides,sol.stars,(-1,1)):
        if a>side.a:
            speed=(q-side.a*side.u)/(a-side.a)
            assert d*side.u+side.c(side.a)<d*speed<d*q/a+side.c(a)
        else:
            assert 0<d*q/a+side.c(a)<=d*side.u+side.c(side.a)
        assert abs(side.u)+side.c(side.a)<11 and abs(q/a)+side.c(a)<11


def inputs():
    for i in list(range(15))+np.rint(np.linspace(15,335,15)).astype(int).tolist():
        a,q,b,j=OLD[i,:4]
        yield ('failure' if i<15 else 'control',i+1,Side(a,q/a,*M),Side(b,j/b,*N))
    # Disjoint wall combinations. Same initial states in ratio/velocity
    # on every material, including reversed flow and compression.
    for i,(k,r,e) in enumerate([(.4,1.25,-.14),(1.8,.7,.17),(.75,.95,.25),(1.4,1.1,-.2)]):
        for j,(a,b,u,v) in enumerate([(.94,.9,.26,.13),(.9,.95,-.2,-.32),
                   (.91,.91,.22,-.18),(.98,.96,-.22,.18)]):
            yield 'external',4*i+j+1,Side(a,u,*M),Side(b*r,v,k,r,e)


class Record:
    def faces(self,u,fields):
        l,r,loss=super().faces(u,fields)
        i=self.m.n//2-1
        self.qface=u[1,i,-1]+l[0,i]
        self.qright=u[1,-1,-1]
        ml,mr=tuple(z[i,-1] for z in fields),tuple(z[i+1,0] for z in fields)
        x,y=u[:,i,-1],u[:,i+1,0]
        self.minloss=min(self.minloss,physical_production(x,y,ml,mr,l[:,i],r[:,i]))
        self.critical+=int(any(abs(v[1]/v[0])>=np.sqrt(c2(v[0],*m[:2])) for v,m in ((x,ml),(y,mr))))
        return l,r,loss

    def stage(self,initial,u,t,dt,rk,forced):
        z=super().stage(initial,u,t,dt,rk,forced)
        self.net+=dt*(4 if rk==2/3 else 1)/6*np.array([self.qface,self.qright])
        return z


class Base(Record,SmoothDG):pass


class Raw(Base):
    def faces(self,u,fields):
        l,r,loss=super().faces(u,fields)
        i=self.m.n//2-1
        ml,mr=tuple(z[i:i+1,-1] for z in fields),tuple(z[i+1:i+2,0] for z in fields)
        x,y=u[:,i:i+1,-1],u[:,i+1:i+2,0]
        a,b,ok=reconstructed(x,y,ml,mr)
        if not ok.all():
            raise ValueError("invalid raw reconstruction")
        l[:,i],r[:,i]=a[:,0],b[:,0]
        self.qface=x[1,0]+a[0,0]
        self.rawmin=min(self.rawmin,physical_production(x,y,ml,mr,a,b)[0])
        return l,r,loss
class Proposed(Record,ImpedanceDG):pass


def setup(job,n,method,legacy=False):
    group,index,L,R=job
    sol=Exact(L,R)
    check_solution(sol)
    m=Mesh(n,2)
    right=np.arange(n)[:,None]>=n//2
    k,r,e=(np.where(right,getattr(R,key),getattr(L,key)) for key in ['k','r','e'])
    cls=Proposed if method=='impedance' else (Raw if method=='raw' else Base)
    d=cls(m,k,r,lambda _:e,periodic=False,material_flux='ghr_es' if method=='checked' else 'path')
    d.minloss=d.rawmin=np.inf
    d.critical=0
    d.net=np.zeros(2)
    if legacy:
        u=sol.sample((m.x-.5)*1e8,right)
    else:
        u=incident_state(m,[L.a,L.a*L.u],[R.a,R.a*R.u])
        assert np.all(u[:,:n//2]==u[:,0,0,None,None])
        assert np.all(u[:,n//2:]==u[:,-1,-1,None,None])
    return d,u,sol


def trial(params):
    job,n,method,legacy=params
    d,u,sol=setup(job,n,method,legacy)
    T=.04
    t=time.process_time()
    z=d.advance(u,0,T,cfl=.27)
    cpu=time.process_time()-t
    assert z.retries==0
    exact=sol.sample((d.m.x-.5)/T,np.arange(n)[:,None]>=n//2)
    A,Q=d.m.integral(abs(z.u-exact))
    budget=d.m.integral((z.u-u)[0,n//2:])-d.net[0]+d.net[1]
    assert abs(budget)<1e-13 and d.minloss>=-1e-12
    return dict(group=job[0],id=job[1],n=n,method=method,star=sol.stars[0][1],
                mean=d.net[0]/T,gap=abs(d.net[0]/T-sol.stars[0][1]),A=A,Q=Q,
                budget=budget,mass=z.mass_error,minimum=z.minimum,critical=d.critical,
                minloss=d.rawmin if method=="raw" else d.minloss,cpu=cpu)


if __name__=='__main__':
    jobs=list(inputs())
    for group,i,L,R in jobs:
        check_solution(Exact(L,R))
    legacy='--legacy' in sys.argv
    tests=[(job,n,method,legacy) for job in jobs for n in ([32,64,128] if legacy or job[0]=='external' else [16,32,64,128])
           for method in ((['impedance'] if job[0]!='external' else ['checked','path','impedance']) if legacy else ['raw','checked','path','impedance'])]
    name='legacy_runs' if legacy else 'incident'
    with ProcessPoolExecutor(5) as pool:
        rows=[]
        for z in pool.map(trial,tests):
            rows.append(z)
            if len(rows)%32==0:
                print(len(rows),flush=True)
                write(name,rows)
    write(name,rows)
