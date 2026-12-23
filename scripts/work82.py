"""Median of three fresh solves, rotate method order within each case."""
from run_phase82 import inputs,solve,OUT,Exact,exact_cells,warm
from concurrent.futures import ProcessPoolExecutor
from statistics import median
import csv
import numpy as np

def replay(job):
    sol=Exact(*job[2:])
    keys=[(n,m) for n in (16,32,64,128,256)
          for m in (('fv','checked','path') if n<=64 else ('fv',))]
    times={key:[] for key in keys}
    data={}
    for rep in range(3):
        for n,m in keys:
            v,q,b,mass,loss,a,c=solve(job,n,m)
            times[n,m].append(c)
            if rep:
                assert np.array_equal(data[n,m][0],v) and q==data[n,m][1]
            else:
                data[n,m]=(v,q,b,mass,loss,a)
        keys=keys[4:]+keys[:4]
    rows=[]
    for (n,m),(v,q,b,mass,loss,a) in data.items():
        A,Q=abs(v-exact_cells(sol,n*3)).mean(axis=1)
        t=times[n,m]
        rows.append(dict(group=job[0],id=job[1],method=m,size=n*3,star=sol.stars[0][1],
                         mean=q,gap=abs(q-sol.stars[0][1]),A=A,Q=Q,half=b,mass=mass,
                         minloss=loss,minimum=a,cpu=median(t),t1=t[0],t2=t[1],t3=t[2]))
    return rows

if __name__=='__main__':
    with ProcessPoolExecutor(5,initializer=warm) as pool,(OUT/'work.csv').open('w') as f:
        for j,rows in enumerate(pool.map(replay,inputs())):
            if not j:
                w=csv.DictWriter(f,rows[0])
                w.writeheader()
            w.writerows(rows)
            f.flush()
