"""Experimental two-impedance material interface. No change to default DG."""
import numpy as np
from .physics import head, c2
from .material_flux import path_penalty, physical_production
from .smooth73 import SmoothDG


def impedance(left, right, ml, mr):
    """Return fluctuations, physical production and non-subcritical mask.

    H and Q are the linearized contact variables. Use the existing path
    outside the two-incoming-characteristic regime. This fallback is not
    a physical selection principle for resonance.
    """
    a,q=left
    b,j=right
    u,v=q/a,j/b
    cl,cr=np.sqrt(c2(a,*ml[:2])),np.sqrt(c2(b,*mr[:2]))
    zl,zr=cl/a,cr/b
    dh=head(b,j,*mr)-head(a,q,*ml)
    dq=j-q
    x=(zr*dq-dh)/(zl+zr)
    y=(zl*dq+dh)/(zl+zr)
    l=np.array([x,(u-cl)*x])
    r=np.array([y,(v+cr)*y])
    loss=zl*x*x+zr*y*y
    fallback=(abs(u)>=cl)|(abs(v)>=cr)
    if np.any(fallback):
        dl,dr,p,_=path_penalty(left,right,ml,mr)
        l,r=np.where(fallback,dl,l),np.where(fallback,dr,r)
        loss=np.where(fallback,p,loss)
    return l,r,loss,fallback


class ImpedanceDG(SmoothDG):
    """Replace only material faces. Interior pairs and ordinary faces unchanged."""
    def faces(self,u,fields):
        l,r,loss=super().faces(u,fields)
        end=l.shape[1]
        idx=np.arange(end)
        nex=(idx+1)%self.m.n
        mask=np.logical_or.reduce([z[idx,-1]!=z[nex,0] for z in fields])
        if np.any(mask):
            i,j=idx[mask],nex[mask]
            left,right=u[:,i,-1],u[:,j,0]
            ml,mr=tuple(z[i,-1] for z in fields),tuple(z[j,0] for z in fields)
            loss-=physical_production(left,right,ml,mr,l[:,i],r[:,i]).sum()
            l[:,i],r[:,i],p,_=impedance(left,right,ml,mr)
            loss+=p.sum()
        return l,r,loss


def resolved_contact(left,right,ml,mr,*,regime=None):
    """Solve a single physical port. Require a unique certified candidate.

    'regime' encodes caller-supplied coupling data, never a fit to observed
    flow. No root found does not prove nonexistence.
    """
    from .resonant import candidates
    from .junction import port_fluctuations
    matched=[z for z in candidates(left,right,ml,mr)
             if regime is None or z.match.regime==regime]
    if len(matched)!=1:
        raise ValueError(f"expected one outgoing contact, found {len(matched)}")
    match=matched[0].match
    dl,dr,loss=port_fluctuations(left,right,ml,mr,match)
    if not np.isfinite(loss) or loss < -1.e-12:
        raise ValueError("physical port entropy check failed")
    return match,dl,dr,loss


def incident_state(mesh,left,right):
    """Piecewise constant Cauchy data. Both endpoints belong to their own cell."""
    if mesh.n%2:
        raise ValueError("contact must coincide with an element face")
    u=np.empty((2,*mesh.x.shape))
    for cells,trace in [(slice(None,mesh.n//2),left),(slice(mesh.n//2,None),right)]:
        u[:,cells]=np.asarray(trace,dtype=float).reshape(2,1,1)
    return u
