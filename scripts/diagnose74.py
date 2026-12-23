"""Common-step replay. Split the signed mass difference on checked traces."""
from run_phase74 import *


class Probe(SmoothDG):
    def faces(self,u,fields):
        dl,dr,loss=super().faces(u,fields)
        i=self.m.n//2-1
        x,y=u[:,i:i+1,-1],u[:,i+1:i+2,0]
        l,r,ok=reconstructed(x,y,M,N)
        assert ok.all()
        raw=x[1,0]+l[0,0]
        if self.raw:
            dl[:,i],dr[:,i]=l[:,0],r[:,0]
        self.values=np.array([x[1,0]+dl[0,i],raw,u[1,-1,-1]])
        return dl,dr,loss


def replay(args):
    idx,n,cfl,legacy=args
    job=list(inputs())[idx]
    _,u,sol=setup(job,n,'checked',legacy)
    m=Mesh(n,2)
    j=n//2
    mask=np.arange(n)[:,None]<j
    ops=[Probe(m,np.where(mask,1.,.6),np.where(mask,1.,.8),
               lambda t:np.where(mask,0.,.1),periodic=False) for _ in range(2)]
    ops[0].raw=True
    ops[1].raw=False
    states=[u.copy(),u.copy()]
    T=.04
    star=sol.stars[0][1]
    t=0.
    total=np.zeros(5)
    history=[]
    while t<T:
        speed=max(np.max(abs(q/a)+np.sqrt(c2(a,op.k,op.r))) for (a,q),op in zip(states,ops))
        dt=min(T-t,cfl/(5*n*speed))
        v=states.copy()
        for frac,rk,w in ((0,1.,1),(1,.25,1),(.5,2/3,4)):
            for k,op in enumerate(ops):
                v[k]=op.stage(states[k],v[k],t+frac*dt,dt,rk,0.)[0]
            f,_,out=ops[0].values
            g,h,out2=ops[1].values
            total+=dt*w/6*np.array([f-star,g-star,g-h,h-f,out2-out])
        states=v
        start=t
        t+=dt
        a,b,d,r,bdy=total
        mass=m.integral((states[1]-states[0])[0,j:])
        assert abs(b-a-d-r)<1e-13 and abs(mass+bdy-(b-a))<1e-13
        history.append(dict(start=start,t=t,dt=dt,raw=a,checked=b,direct=d,feedback=r,
                            net=b-a,absolute_gap=abs(b)-abs(a),mass=mass,boundary=bdy))
    if idx==0: write(('legacy_' if legacy else '')+'history_%d_%g'%(n,cfl),history)
    def crossing(field,sign):
        return next(((z['start'],z['t']) for z in history if z[field]*sign>1e-15),(None,None))
    lo,hi=crossing('absolute_gap',1)
    return dict(id=idx+1,n=n,cfl=cfl,first_gap=history[0]['absolute_gap'],lo=lo,hi=hi,
                raw_zero=crossing('raw',-1)[1],checked_zero=crossing('checked',-1)[1],
                **history[-1])


if __name__=='__main__':
    jobs=[(i,64,.27) for i in range(15)]+[(0,n,c) for n,c in
                                          ((32,.27),(128,.27),(64,.135),(64,.0675))]
    with ProcessPoolExecutor(5) as pool:
        legacy='--legacy' in sys.argv
        write('legacy_mechanism' if legacy else 'mechanism',list(pool.map(replay,[(*z,legacy) for z in jobs])))
