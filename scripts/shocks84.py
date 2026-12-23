"""Use the phase 80 benchmark unchanged except for its solver binding."""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from itertools import product
import shock80
from collapsible_wb.unified84 import UnifiedDG

def trial(job):
    original=shock80.SmoothDG
    try:
        shock80.SmoothDG=UnifiedDG
        r=shock80.trial(job)
    finally:
        shock80.SmoothDG=original
    assert r['minimum']>0 and abs(r['mass'])<1e-13 and r['retries']==0
    return r

if __name__=='__main__':
    jobs=product((64,128,256,512,1024),('smooth','pair'),(.9,.8),(-1.6,1.6),(0.,.25,.5))
    out=Path(__file__).resolve().parents[1]/'results/phase84'
    with ProcessPoolExecutor(5) as pool,(out/'shock.csv').open('w') as f:
        for i,r in enumerate(pool.map(trial,jobs)):
            if not i:
                w=csv.DictWriter(f,r)
                w.writeheader()
            w.writerow(r)
            f.flush()
