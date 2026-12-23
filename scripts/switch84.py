"""Resolve D/S=1 on both discharge perturbation rays, separately from face switches."""
from local84 import example,save
from scipy.optimize import brentq
import numpy as np

def sweep():
    for p in (1,2,3):
        op,x=example(p)
        f=op.fields(0)
        for direction in (-1,1):
            def eval_at(t):
                u=x.copy()
                u[1,0,0]+=direction*t
                _,s,d=op.scales(u,f)
                return u,(d/s)[0]
            root=brentq(lambda t:eval_at(t)[1]-1,0,.8,xtol=1e-15)
            for target in (1.e-2,1.e-3,1.e-4,1.e-5,1.e-6):
                for side in (-1,1):
                    u,ratio=eval_at(root*(1+side*target))
                    w=op.weight(u,f,None)[0]
                    delta=np.max(abs(op.volume(u,f,None)-op.conservative(u,f,False)))
                    assert (ratio-1)*side>0
                    yield dict(p=p,direction=direction,root=root,offset=side*target,ratio=ratio,
                               weight=w,excess=delta,entropy=op.entropy_residual(u,0,.5))

if __name__=='__main__':
    save('switch',sweep())
