"""Independent O2 WB-GHR-HLL specialization to a single material step.
Pimentel-Garcia et al., arXiv:2508.20638v1, 3.14-18, 3.19-20 and §3.4.
No friction or gravity. The incident branch is subcritical throughout.
"""
import numpy as np
from .physics import head, flux, c2, invert
from .material_flux import physical_production


def hll(x, y, k, r):
    # Use the two signal estimates printed immediately after (3.18).
    a=x[1]/x[0]-np.sqrt(c2(x[0],k,r))
    b=y[1]/y[0]+np.sqrt(c2(y[0],k,r))
    lo=np.minimum(np.minimum(a,b),0.)
    hi=np.maximum(np.maximum(a,b),0.)
    if np.any(hi<=lo):
        raise ValueError('degenerate signal bounds')
    return (hi*flux(*x,k,r)-lo*flux(*y,k,r)+lo*hi*(y-x))/(hi-lo)


def project(x,m,n):
    if np.any((x[1]/x[0])**2 >= c2(x[0],*m[:2])):
        raise ValueError("outside subcritical branch")
    return np.array([invert(head(*x,*m),x[1],*n),x[1]])


class ContactFV:
    def __init__(self,n,L,R):
        if n%2 or n<4:
            raise ValueError('contact must be aligned')
        self.n=n
        self.L,self.R=L,R
        self.k,self.r=(np.where(np.arange(n)<n//2,a,b) for a,b in zip(L[:2],R[:2]))
        self.shared=R if R[::-1]>L[::-1] else L
        self.minimum=self.loss=np.inf
        self.net=np.zeros(3)

    def residual(self,u):
        j=self.n//2
        # Relative to each cell's stationary extension, the central
        # perturbation vanishes. Only the two crossing differences change.
        prev=np.diff(u,axis=1)
        nxt=prev.copy()
        prev[:,j-1]=project(u[:,j],self.R,self.L)-u[:,j-1]
        nxt[:,j-1]=u[:,j]-project(u[:,j-1],self.L,self.R)
        a,b=prev[:,:-1],nxt[:,1:]
        slope=np.zeros_like(u)
        slope[:,1:-1]=.25*(np.sign(a)+np.sign(b))*np.minimum(abs(a),abs(b))
        plus,minus=u+slope,u-slope
        self.minimum=min(self.minimum,float(np.min(u[0]-abs(slope[0]))))
        if self.minimum<=0:
            raise ValueError("nonpositive reconstruction")
        x,y=plus[:,j-1],minus[:,j]
        m=self.shared
        X=x if m==self.L else project(x,self.L,m)
        Y=y if m==self.R else project(y,self.R,m)
        if any((v[1]/v[0])**2>=c2(v[0],*w[:2]) for v,w in ((x,self.L),(y,self.R))):
            raise ValueError('critical trace')
        # Discard the homogeneous interface entry at the material jump.
        f=hll(plus[:,:-1],minus[:,1:],self.k[:-1],self.r[:-1])
        f[:,j-1]=hll(X,Y,*m[:2])
        dl=f[:,j-1]-flux(*X,*m[:2])
        dr=flux(*Y,*m[:2])-f[:,j-1]
        self.loss=min(self.loss,float(physical_production(x,y,self.L,self.R,dl,dr)))
        ends=flux(*u[:,[0,-1]],self.k[[0,-1]],self.r[[0,-1]])
        change=-np.diff(np.column_stack((ends[:,0],f,ends[:,1])),axis=1)
        change[:,j-1]+=flux(*X,*m[:2])-flux(*x,*self.L[:2])
        change[:,j]+=flux(*y,*self.R[:2])-flux(*Y,*m[:2])
        return self.n*change,np.array([ends[0,0],f[0,j-1],ends[0,1]])

    def advance(self,u,T):
        t=0.
        while t<T:
            speed=np.max(abs(u[1]/u[0])+np.sqrt(c2(u[0],self.k,self.r)))
            dt=min(.5/(self.n*speed),T-t)
            a,q=self.residual(u)
            stage=u+dt*a
            if np.min(stage[0])<=0:
                raise ValueError('RK stage')
            b,r=self.residual(stage)
            u=u+dt*.5*(a+b)
            self.net+=dt*.5*(q+r)
            if not np.isfinite(u).all() or np.min(u[0])<=0:
                raise ValueError('RK update')
            t+=dt
        return u
