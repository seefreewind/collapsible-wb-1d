"""Recalculate the Phase 84 gates and paired effects from CSV snapshots."""
from pathlib import Path
import csv,math,statistics
def compute(get):
    def values(f,k):
        return [float(r[k]) for r in get(84,f)]
    def peak(f,k):
        return max(map(abs,values(f,k)))
    def key(r):
        return tuple(float(r[k]) for k in ('n','left','velocity','phase'))
    original={(key(r),r['method']):r for f in ('shock','fine') for r in get(80,f)}
    new={(key(r),r['method']):r for r in get(84,'shock')}
    cases=sorted({k for k,m in original})
    assert len(new)==120 and len(cases)==60 and len(original)==180
    assert min(values('shock','minimum'))>0 and peak('shock','mass')<1e-13 and peak('shock','retries')==0
    assert len(get(84,'contacts'))==414
    for a,b in zip(get(84,'contacts'),get(82,'matched'),strict=True):
        assert all(a[k]==b[k] for k in a if k!='cpu')
    assert len(get(84,'cuff'))==7 and min(values('cuff','minimum'))>0 and peak('cuff','mass')<1e-13 and peak('cuff','retries')==0
    for case in ['B1','B2']:
        rows=sorted((r for r in get(84,'cuff') if r['case']==case),key=lambda r:int(r['n']))
        assert all(float(a[k])>float(b[k]) for a,b in zip(rows,rows[1:]) for k in ('A','Q'))
        if case=='B1':assert max(float(r['drift']) for r in rows)<1e-12
    for f,n in [('contraction',360),('momentum',36),('balance',9),('switch',60),('perturb',36),('mms',4)]:
        assert len(get(84,f))==n
    assert max(peak('balance',k) for k in ('A','Q','new','retries'))<1e-13
    assert all(max(values(f,'entropy'))<=1e-13 for f in ('perturb','switch','contraction'))
    assert peak('momentum','weight')==0 and peak('momentum','scaled')<.13
    orders=[math.log2(values('mms',k)[-2]/values('mms',k)[-1]) for k in ('A','Q')]
    assert min(orders)>2.90
    stats=[dict(A=peak('balance','A'),Q=peak('balance','Q'),residual=peak('balance','new'),
        entropy=max(values('contraction','entropy')),mass=peak('contraction','mass'),momentum=peak('momentum','scaled'),
        orderA=orders[0],orderQ=orders[1],cuffmin=min(values('cuff','minimum')),cuffmass=peak('cuff','mass'))]
    rows=[]
    for m in ('smooth','pair'):
        for metric in ('speed_error','threshold','A','Q'):
            a,b,c=[[float(source[k,method][metric]) for k in cases] for source,method in
                    [(original,'split'),(original,m),(new,m)]]
            def wins(x,y):
                return sum(u<v-1e-12 for u,v in zip(x,y))
            rows.append(dict(method=m,metric=metric,old=statistics.median(b),new=statistics.median(c),
                vs_split=wins(c,a),vs_old=wins(c,b),worse=wins(b,c),max_change=max(abs(x-y) for x,y in zip(b,c)),
                finest=wins(c[-12:],a[-12:]),negative=sum(x<y-1e-12 and k[2]<0 for k,x,y in zip(cases,c,a))))
    return rows,stats
if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]/'results'
    def read(i,k):
        with (root/f'phase{i}'/(k+'.csv')).open() as f:
            return list(csv.DictReader(f))
    for key,rows in zip(('summary','stats'),compute(read)):
        with (root/'phase84'/(key+'.csv')).open('w') as f:
            w=csv.DictWriter(f,rows[0])
            w.writeheader()
            w.writerows(rows)
