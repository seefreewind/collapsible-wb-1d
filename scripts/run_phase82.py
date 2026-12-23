"""Matched storage, same incident states and open boundaries. Run from repo root."""
from run_phase74 import inputs,setup,ROOT,check_solution,Exact,flux
from collapsible_wb.contact82 import ContactFV
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import csv,time
from pathlib import Path

T=.04
OUT=ROOT/'results/phase82'
def exact_cells(sol,n):
    # Integral of U in similarity coordinates is [xi U - F] on
    # each material separately, also across shocks by RH.
    edges=(np.linspace(0,1,n+1)-.5)/T
    pieces=[]
    for right,s in enumerate(sol.sides):
        z=edges[right*n//2:(right+1)*n//2+1]
        u=sol.sample(z,bool(right))
        pieces.append(n*T*np.diff(z*u-flux(*u,s.k,s.r),axis=1))
    return np.hstack(pieces)

def dg_cells(u):
    # Exact thirds of the quadratic in reference coordinates -1,0,1.
    x=np.linspace(-1,1,4)
    P=np.array([x**3/6-x*x/4,x-x**3/3,x**3/6+x*x/4])
    return (u@(1.5*np.diff(P,axis=1))).reshape(2,-1)

def solve(job,n,method):
    group,i,L,R=job
    size=n*3
    if method=='fv':
        op=ContactFV(size,(L.k,L.r,L.e),(R.k,R.r,R.e))
        u=np.array([[L.a,R.a],[L.a*L.u,R.a*R.u]]).repeat(size//2,axis=1)
        start=time.process_time()
        v=op.advance(u,T)
        cpu=time.process_time()-start
        diff=(v-u)[0]
        q=op.net[1]
        half=diff[size//2:].sum()/size-q+op.net[2]
        mass=diff.mean()-op.net[0]+op.net[2]
        loss,minimum=op.loss,op.minimum
    else:
        op,u,_=setup(job,n,method)
        start=time.process_time()
        z=op.advance(u,0,T,cfl=.27)
        cpu=time.process_time()-start
        assert z.retries==0
        v=dg_cells(z.u)
        q=op.net[0]
        half=op.m.integral((z.u-u)[0,n//2:])-q+op.net[1]
        mass,loss,minimum=z.mass_error,op.minloss,z.minimum
    assert max(abs(mass),abs(half))<1e-13 and minimum>0
    return v,q/T,half,mass,loss,minimum,cpu

def trial(args):
    job,n=args
    sol=Exact(*job[2:])
    check_solution(sol)
    truth=exact_cells(sol,3*n)
    rows=[]
    for method in ('fv','checked','path'):
        v,q,b,m,l,a,c=solve(job,n,method)
        A,Q=abs(v-truth).mean(axis=1)
        rows.append(dict(group=job[0],id=job[1],dg_n=n,dofs_per_field=n*3,method=method,
                         star=sol.stars[0][1],mean=q,gap=abs(q-sol.stars[0][1]),A=A,Q=Q,
                         half=b,mass=m,minloss=l,minimum=a,cpu=c))
    return rows

def warm():
    job=next(inputs())
    for method in ('fv','checked','path'):
        solve(job,8,method)

if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(5,initializer=warm) as pool,(OUT/'matched.csv').open('w') as f:
        for j,rows in enumerate(pool.map(trial,[(job,n) for job in inputs() for n in (16,32,64)])):
            if not j:
                w=csv.DictWriter(f,rows[0])
                w.writeheader()
            w.writerows(rows)
            f.flush()
