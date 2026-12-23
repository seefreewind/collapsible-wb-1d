"""Compare identical states on each face before and after a datum shift."""
import csv
from pathlib import Path
import numpy as np
from collapsible_wb.lgl_sbp import Mesh
from collapsible_wb.solver_dg import DG

def trace(p, r, q):
    n = q.size
    u = np.ones((2, n*2, 2))
    u[1] = np.repeat(q, 2)[:, None]
    pe = np.column_stack((p,r)).reshape(-1,1)
    m = DG(Mesh(n*2,1),1.,1.,lambda t: pe,periodic=False)
    l,b,_ = m.faces(u,m.fields(0))
    return np.vstack([l[:,::2], b[:,::2]])

def scan():
    for offset in [0., 1., -1., 1e4, 1e8, -1e8]:
        q, dp = np.meshgrid([-5.,-1.,-.1,0.,.1,1.,5.],
                            np.outer([1.,-1.],np.logspace(-18,-3,61)).flatten())
        p = np.full(q.size,offset)
        r = p + dp.flatten()
        keep = p != r
        q,p,r = q.flatten()[keep],p[keep],r[keep]
        d = r-p
        f = trace(p,r,q)
        ref = trace(0*p,d,q)
        la,lq,ra,rq = f
        loss = -d*(q+la)+q*(lq-q*la)+q*(rq-q*ra)
        yield dict(offset=offset,stored=len(q),rounded_away=int((~keep).sum()),
                   mismatch=int(np.any(f!=ref,axis=0).sum()),
                   minimum=float(loss.min()),negative_beyond_roundoff=int(
                      (loss < -32*np.finfo(float).eps*abs(d)*(1+abs(q))).sum()))
if __name__=='__main__':
    rows=list(scan())
    w=csv.DictWriter(__import__('sys').stdout,rows[0])
    w.writeheader()
    w.writerows(rows)
