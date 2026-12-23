"""Opt-in regularized equilibrium weight. The fluxes and stage solver are inherited."""
import numpy as np
from .physics import wall,head,c2
from .smooth73 import SmoothDG


class UnifiedDG(SmoothDG):
    """Use the physical dimensionless cell width to scale the wall variation.

    Like SmoothDG, no supplied drag equilibrium. Spatially homogeneous K,A0
    use the old operator exactly, including its zero external span rule.
    """
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.uniform_wall = not (np.ptp(self.k,axis=1).any() or np.ptp(self.r,axis=1).any())

    def scales(self,state,fields):
        a,q=state
        k,r,e=fields
        mean=(a @ (self.m.w/2))[:,None]
        E=np.ptp(wall(mean,k,r)+e,axis=1)
        wall_scale=np.ptp(k,axis=1)+k.max(1)*np.ptp(r,axis=1)/r.max(1)
        span=np.maximum(E,self.m.weights.sum()*wall_scale)
        defect=np.ptp(head(a,q,k,r,e),axis=1)+np.ptp(q,axis=1)*np.sqrt(c2(r[:,0],k[:,0],r[:,0]))/r[:,0]
        return E,span,defect

    def weight(self,state,fields,ref):
        if self.uniform_wall:
            return super().weight(state,fields,ref)
        _,scale,defect=self.scales(state,fields)
        ratio=np.divide(defect,scale,out=np.ones_like(defect),where=scale>0)
        return (1-np.minimum(1.,ratio)**2)**2
