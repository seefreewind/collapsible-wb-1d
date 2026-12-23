from run_phase74 import *
from collapsible_wb.interface74 import resolved_contact

CASES=[
    ((.84,1.419978281781613),(.2,1.1320835524093555),M,(.35,.7,-14.295983122425845)),
    ((.8,.44333000871375455),(.32,.34640320843511235),M,(.35,.7,-.9418503317806542)),
    ((.5312203257889359,1.7176321028710444),(.27252205788809525,.4974790279549857),
     (1.331462302834198,1.,0.),(.9411240602724381,.7972131595003379,-.382509846527455))]


def check():
    rows=[]
    for i,(left,right,m,n) in enumerate(CASES):
        for reverse in [False,True]:
            a,b,c,d=(np.array(left),np.array(right),m,n) if not reverse else (
                np.array(right)*[1,-1],np.array(left)*[1,-1],n,m)
            options=candidates(a,b,c,d)
            assert len(options)==(2 if i==2 else 1)
            if len(options)>1:
                try: resolved_contact(a,b,c,d)
                except ValueError as exc: assert 'found 2' in str(exc)
                else: raise AssertionError('silent branch choice')
            for z in options:
                match,l,r,p=resolved_contact(a,b,c,d,regime=z.match.regime)
                h=head(*match.left,*c)-head(*match.right,*d)
                assert abs(h)<1e-10 and abs(a[1]+l[0]-b[1]+r[0])<1e-12
                dl,_,_,fb=impedance(a,b,c,d)
                rows.append(dict(case=i+1,reverse=reverse,branch=match.regime,flow=match.left[1],
                                 loss=p,head_jump=h,local_flux=a[1]+dl[0],fallback=fb))
    return rows


if __name__=='__main__':write('resonance',check())
