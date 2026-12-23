from run_phase74 import *

def read(name):
    with (OUT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))

def aggregate(rows):
    summaries=[]
    for group in ['failure','control','external']:
        for n in [0,128]:
            z=[r for r in rows if r['group']==group and (not n or int(r['n'])==n)]
            methods=['raw','checked','path','impedance']
            def index(m):
                return {(r['id'],r['n']):r for r in z if r['method']==m}
            ids=sorted(index('raw'))
            assert len(ids)==((16 if n else 48) if group=='external' else (15 if n else 60))
            for m in methods:
                data=index(m)
                assert len(data)==len(ids)
                d=dict(group=group,n=n,method=m,total=len(data))
                for key in ['gap','A','Q']:
                    values=np.array([float(data[i][key]) for i in ids])
                    d[key]=np.median(values)
                    for ctrl in ['raw','path','checked']:
                        c=index(ctrl)
                        diff=values-np.array([float(c[i][key]) for i in ids])
                        d[key+'_beats_'+ctrl]=int((diff< -1e-12).sum())
                        d[key+'_ties_'+ctrl]=int((abs(diff)<=1e-12).sum())
                summaries.append(d)
    return summaries

if __name__=='__main__':
    runs=read('incident')
    assert len(runs)==672
    for r in runs:
        if r['method']!='raw': assert float(r['minloss'])>=-1e-12
        assert float(r['minimum'])>0 and max(abs(float(r[k])) for k in ['mass','budget'])<1e-13
    write('summary',aggregate(runs))
    with (ROOT/'results/phase73/transport_all.csv').open() as f:
        old=list(csv.DictReader(f))
    def key(r):return (r['id'],r['n'],r['method'])
    legacy={key(r):r for r in old}
    paired=[]
    for r in runs:
        if r['group']=='failure' and key(r) in legacy:
            paired.append(dict(id=r['id'],n=r['n'],method=r['method'],
                    seeded=legacy[key(r)]['gap'],incident=r['gap']))
    assert len(paired)==180
    write('initialization',paired)
