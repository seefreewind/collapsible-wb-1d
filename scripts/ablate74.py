"""Factorial intervention on the mass/momentum components for diagnosis only."""
from run_phase74 import *


class Component(SmoothDG):
    def faces(self,u,fields):
        dl,dr,loss=super().faces(u,fields)
        i=self.m.n//2-1
        x,y=u[:,i:i+1,-1],u[:,i+1:i+2,0]
        l,r,valid=reconstructed(x,y,M,N)
        assert valid.all()
        for k in range(2):
            if not self.mask & (1<<k):
                dl[k,i],dr[k,i]=l[k,0],r[k,0]
        self.q=x[1,0]+dl[0,i]
        self.minimum=min(self.minimum,physical_production(x[:,0],y[:,0],M,N,dl[:,i],dr[:,i]))
        return dl,dr,loss


def run(args):
    n,mask=args
    _,v,sol=setup(next(inputs()),n,'checked')
    rows=list(csv.DictReader((OUT/('history_%d_0.27.csv'%n)).open()))
    left=np.arange(n)[:,None]<n//2
    d=Component(Mesh(n,2),np.where(left,1.,.6),np.where(left,1.,.8),
                lambda _:np.where(left,0.,.1),periodic=False)
    d.mask,d.minimum=mask,np.inf
    error=0.
    maxcfl=0.
    for row in rows:
        t=float(row['start'])
        dt=float(row['dt'])
        init=v
        maxcfl=max(maxcfl,dt*n*5*np.max(abs(v[1]/v[0])+np.sqrt(c2(v[0],d.k,d.r))))
        for frac,rk,w in ((0,1.,1),(1,.25,1),(.5,2/3,4)):
            v=d.stage(init,v,t+dt*frac,dt,rk,0.)[0]
            error+=dt*w/6*(d.q-sol.stars[0][1])
    if mask in (0,3):
        assert abs(error-float(rows[-1]['checked' if mask else 'raw']))<1e-12
    return dict(n=n,mask=mask,error=error,mean_gap=abs(error/.04),minloss=d.minimum,maxcfl=maxcfl)


if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        write('ablate',list(pool.map(run,[(n,k) for n in [32,64,128] for k in range(4)])))
