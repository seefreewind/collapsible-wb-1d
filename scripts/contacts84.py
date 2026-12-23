"""Replay the full equal-storage suite without changing phase 74/82."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv
import run_phase74
import run_phase82
from collapsible_wb.unified84 import UnifiedDG

class Updated(run_phase74.Record,UnifiedDG):
    pass

def compare(job):
    original=run_phase74.Base
    try:
        run_phase74.Base=Updated
        return run_phase82.trial(job)
    finally:
        run_phase74.Base=original

if __name__=='__main__':
    root=run_phase82.ROOT/'results'
    with (root/'phase82/matched.csv').open() as f:
        old=list(csv.DictReader(f))
    with ProcessPoolExecutor(4) as pool,(root/'phase84/contacts.csv').open('w') as f:
        idx=0
        for rows in pool.map(compare,[(job,n) for job in run_phase74.inputs() for n in (16,32,64)]):
            if not idx:
                w=csv.DictWriter(f,rows[0])
                w.writeheader()
            for row in rows:
                assert all(str(v)==old[idx][k] for k,v in row.items() if k!='cpu'),(row,old[idx])
                w.writerow(row)
                idx+=1
            f.flush()
        assert idx==len(old)==414
