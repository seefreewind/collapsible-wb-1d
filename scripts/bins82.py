"""Audit budget comparisons after restricting every solution to 48 bins."""
from run_phase82 import OUT,inputs,Exact,solve,exact_cells
from summary82 import read,methods
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import csv

def restrict(params):
    job,choices=params
    sol=Exact(*job[2:])
    truth=exact_cells(sol,48)
    rows=[]
    cache={}
    for r in choices:
        for method in methods:
            size=int(r[method])
            if (method,size) not in cache:
                cache[method,size]=solve(job,size//3,method)
            v,q,*_=cache[method,size]
            means=v.reshape(2,48,-1).mean(-1)
            A,Q=abs(means-truth).mean(axis=1)
            rows.append(dict(group=job[0],id=job[1],limit=r['limit'],method=method,size=size,
                             gap=abs(q-sol.stars[0][1]),A=A,Q=Q))
    return rows

if __name__=='__main__':
    cases=read(OUT/'selected.csv')
    with ProcessPoolExecutor(4) as pool,(OUT/'bins.csv').open('w') as f:
        w=None
        for i,rows in enumerate(pool.map(restrict,[(job,[r for r in cases if int(r['eligible'])
              and (r['group'],int(r['id']))==job[:2]]) for job in inputs()])):
            if not rows:
                continue
            if w is None:
                w=csv.DictWriter(f,rows[0])
                w.writeheader()
            w.writerows(rows)
    from summary82 import common_bins
    rows=common_bins(read(OUT/'bins.csv'),cases,read(OUT/'work.csv'))
    with (OUT/'common.csv').open('w') as f:
        w=csv.DictWriter(f,rows[0])
        w.writeheader()
        w.writerows(rows)
