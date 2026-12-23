"""Run the variable-wall Python solver on both stored MUSCL-8192 references."""
import csv,ctypes as ct,subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from collapsible_wb.unified84 import UnifiedDG
from collapsible_wb.eye66 import flags
from collapsible_wb.lgl_sbp import Mesh
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/phase84'
LIB=OUT/'tmp/port.so'

def run(job):
    key,n=job
    L=8 if key=='B1' else 1
    m=Mesh(n,2)
    if L!=1:
        m.x=(m.x-.5)*L+.5
        m.dxop/=L
        m.weights*=L
    shape=np.sin(np.pi*np.clip(m.x,0,1))**6
    def pressure(t):
        return 48*shape*np.sin(np.pi*t/.64)**2
    fn=ct.CDLL(str(LIB)).port61
    fn.argtypes=[ct.c_double,ct.c_double,ct.c_int,ct.POINTER(ct.c_double)]
    fn.restype=None
    def port(a,q,d):
        result=(ct.c_double*2)()
        fn(a,q,d,result)
        return result[0],result[1]
    op=UnifiedDG(m,1.,1.,pressure,periodic=False,port=port if L==1 else None,
                 sensor=lambda u,t:flags(u,1.,1.,pressure(t)))
    u=np.stack([np.ones_like(shape),np.full_like(shape,.12)])
    with np.load(ROOT/f'results/phase63/{key}/muscl8192.npz') as data:
        times=data['times']
        ref=data['values'].reshape(len(times),2,n,-1).mean(-1)
    vals=[u@(m.w/2)]
    prev=[0.,vals[0]]
    drift=0.
    def observe(t,v):
        nonlocal drift
        drift=max(drift,abs(v[1,0,0]-.12),abs(v[1,-1,-1]-.12))
        b=v@(m.w/2)
        while len(vals)<len(times) and times[len(vals)]<=t:
            vals.append(prev[1]+(b-prev[1])*(times[len(vals)]-prev[0])/(t-prev[0]))
        prev[:]=[t,b]
    z=op.advance(u,0.,times[-1],cfl=.27*L,observer=observe,max_steps=150000)
    assert len(vals)==len(times) and z.minimum>0 and z.retries==0 and abs(z.mass_error)<1e-13
    assert L==1 or drift<1e-12
    A,Q=np.trapezoid(L*abs(np.asarray(vals)-ref).mean(-1),times,axis=0)/times[-1]
    return dict(case=key,n=n,A=A,Q=Q,mass=z.mass_error,minimum=z.minimum,retries=z.retries,
                steps=len(z.history),drift=drift,T=times[-1])

if __name__=='__main__':
    subprocess.run(['c++','-O3','-std=c++17','-shared','-fPIC',str(ROOT/'src/collapsible_wb/cuff61.cpp'),'-o',str(LIB)],check=True)
    jobs=[('B2',256),('B1',1024),('B2',128),('B1',512),('B2',64),('B1',256),('B2',32)]
    with ProcessPoolExecutor(4) as pool,(OUT/'cuff.csv').open('w') as f:
        for i,row in enumerate(pool.map(run,jobs)):
            if not i:
                writer=csv.DictWriter(f,row)
                writer.writeheader()
            writer.writerow(row)
            f.flush()
