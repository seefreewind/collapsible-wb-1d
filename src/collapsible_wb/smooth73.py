"""Experimental SBP volume pairs for smooth, nodally sampled wall data."""
import numpy as np
from .momentum69 import MomentumDG, _Volume, pair
from .adaptive70 import AdaptiveDG
from .sonic_path import SonicPathDG
from .physics import wall, head, c2


def smooth_pair(left, right, ml, mr, low=False):
    """Freeze only the secant law. Keep the full physical pressure jump."""
    k, r, e = ml
    l, s, f = mr
    km, rm = (k+l)/2, (r+s)/2
    a, b = left[0], right[0]
    offset_l = wall(a,k,r)-wall(a,km,rm)
    offset_r = wall(b,l,s)-wall(b,km,rm)
    return pair(left,right,km,rm,f-e+offset_r-offset_l,low)


class SmoothDG(SonicPathDG, _Volume):
    """For smooth wall data inside each cell. Discontinuities belong on faces.

    No prescribed friction equilibrium. Use advance and blended_rhs, as for
    SonicPathDG. The optional lift is neutral in the entropy contraction.
    """
    volume = MomentumDG.volume
    difference = MomentumDG.difference
    floor_weights = AdaptiveDG.floor_weights

    def __init__(self,*args,gain=.5,**kw):
        super().__init__(*args,**kw)
        if self.reference is not None or not np.isfinite(gain) or gain<0:
            raise ValueError("requires no reference and finite nonnegative gain")
        self.gain, self.pressure_guard = gain, True
        self.i,self.j=np.triu_indices(self.m.p+1,1)
        self.matched=(self.k[:,-1]==np.roll(self.k[:,0],-1)) & (self.r[:,-1]==np.roll(self.r[:,0],-1))
        if not self.periodic:
            self.matched[-1]=False

    def stage(self,initial,u,t,dt,rk,forced):
        if not np.all((np.asarray(forced)>=0)&(np.asarray(forced)<=1)):
            raise ValueError("invalid forced blend")
        return super().stage(initial,u,t,dt,rk,np.maximum(forced,self.floor_weights(u,t)))

    def weight(self,state,fields,ref):
        a,q=state
        k,r,e=fields
        mean=(a @ (self.m.w/2))[:,None]
        span=np.ptp(wall(mean,k,r)+e,axis=1)
        d=np.ptp(head(a,q,k,r,e),axis=1)+np.ptp(q,axis=1)*np.sqrt(c2(r[:,0],k[:,0],r[:,0]))/r[:,0]
        ratio=np.divide(d,span,out=np.ones_like(d),where=span>0)
        return (1-np.minimum(1.,ratio)**2)**2

    def conservative(self,state,fields,low):
        out=np.zeros_like(state)
        i,j=(slice(None,-1),slice(1,None)) if low else (self.i,self.j)
        dl,dr=smooth_pair(state[:,:,i],state[:,:,j],tuple(v[:,i] for v in fields),
                          tuple(v[:,j] for v in fields),low)
        if low:
            out[:,:,:-1]-=dl/self.m.weights[:-1]
            out[:,:,1:]-=dr/self.m.weights[1:]
            k,r,e=fields
            mean=(state[0] @ (self.m.w/2))[:,None]
            # Offset the wall potential by its value at the cell mean.
            # The lift must still use the true entropy variables.
            offset=wall(mean,k,r)-wall(mean,k[:,:1],r[:,:1])
            out+=self.lift(state,fields,offset)/self.m.weights
        else:
            for t,(l,b) in enumerate(zip(i,j)):
                out[:,:,l]-=2*self.m.dxop[l,b]*dl[:,:,t]
                out[:,:,b]+=2*self.m.dxop[b,l]*dr[:,:,t]
        return out

    def lift(self, state, fields, offset):
        """Return the change in width-weighted low-order residuals."""
        a, q = state
        k, r, e = fields
        u = q / a
        m = self.m
        abar = a @ (m.w / 2)
        c_sq = c2(abar, k[:, 0], r[:, 0])

        def center(z):
            z = z - z[:, :1]
            return z - z.mean(axis=1, keepdims=True)

        b = center(e+offset)
        # Width-weighted mismatch for a column at constant area and velocity.
        gap = -(b @ m.dxop.T) * m.weights
        half = 0.5 * np.diff(e+offset)
        gap[:, :-1] += half
        gap[:, 1:] += half
        f = abar[:, None] * (gap - gap.mean(axis=1, keepdims=True))
        du = center(u)
        v0 = center(wall(a, k, r) - offset - 0.5 * u * u)
        den = (b * b + v0 * v0 + c_sq[:, None] * du * du).sum(1, keepdims=True)
        ratio = lambda x: np.divide(x, den, where=den > 0, out=np.zeros_like(x))
        return np.stack(
            (
                -b * ratio((du * f).sum(1, keepdims=True)),
                f * ratio(((v0 + b) * b).sum(1, keepdims=True)),
            )
        )

