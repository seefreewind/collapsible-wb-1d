"""Summaries computed from paired observations with no error-based grid selection."""
import csv
from pathlib import Path
from statistics import median
from collections import defaultdict
from math import isfinite

methods=('fv','checked','path')
metrics=('gap','A','Q')
def summarize(work,matched):
    cases=defaultdict(dict)
    for r in work:
        for k in ('star','mean','gap','A','Q','half','mass','minloss','minimum','cpu','t1','t2','t3'):
            r[k]=float(r[k])
            assert isfinite(r[k])
        assert r['cpu']==median(r[k] for k in ('t1','t2','t3'))>0
        assert abs(r['mean']-r['star'])==r['gap']
        assert r['minimum']>0 and max(abs(r[k]) for k in ('half','mass'))<1e-13
        assert r['method']=='fv' or r['minloss']>=-1e-12
        idx=(r['group'],int(r['id']))
        item=(r['method'],int(r['size']))
        assert item not in cases[idx]
        cases[idx][item]=r
    assert len(cases)==46 and all(len(v)==11 for v in cases.values())
    seen=set()
    for r in matched:
        idx=(r['group'],int(r['id']))
        key=(r['method'],int(r['dofs_per_field']))
        assert key[1]==3*int(r['dg_n'])<=192
        assert (idx,key) not in seen
        seen.add((idx,key))
        for k in ('star','mean','gap','A','Q','half','mass','minimum','minloss'):
            assert cases[idx][key][k]==float(r[k])
    assert len(seen)==414
    result=[]
    def add(group,design,triples):
        for m in methods:
            rows=[v[m] for v in triples]
            line=dict(group=group,design=design,method=m,count=len(rows))
            for k in (*metrics,'cpu','size'):
                line[k]=median(float(r[k]) for r in rows)
            for k in metrics:
                line[k+'_wins']=sum(v[m][k]<v['fv'][k]-1e-12 for v in triples)
                line[k+'_ties']=sum(abs(v[m][k]-v['fv'][k])<=1e-12 for v in triples)
            line['negative']=sum(r['minloss']<-1e-12 for r in rows)
            result.append(line)
    for g in ('all','failure','control','external'):
        subset=[v for k,v in cases.items() if g in ('all',k[0])]
        for n in (0,48,96,192):
            add(g,str(n),[{m:v[m,b] for m in methods} for v in subset
                          for b in (48,96,192) if n in (0,b)])
    selected=[]
    for limit in (.25,.5):
        triples=[]
        for idx,v in cases.items():
            choices={m:max((n for (a,n),r in v.items() if a==m and r['cpu']<=limit),default=0)
                     for m in methods}
            eligible=all(choices.values())
            selected.append(dict(group=idx[0],id=idx[1],limit=limit,eligible=int(eligible),**choices))
            if eligible:
                triples.append({m:v[m,choices[m]] for m in methods})
        if not triples:
            raise RuntimeError(f"No complete comparison within {limit} CPU seconds on this machine")
        add('all','cpu'+str(limit),triples)
    return result,selected

def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))

if __name__=='__main__':
    out=Path(__file__).resolve().parents[1]/'results/phase82'
    for name,rows in zip(('summary','selected'),summarize(read(out/'work.csv'),read(out/'matched.csv'))):
        with (out/(name+'.csv')).open('w') as f:
            w=csv.DictWriter(f,rows[0])
            w.writeheader()
            w.writerows(rows)

def common_bins(data,selected,work):
    lookup={(r['group'],r['id'],r['method'],int(r['size'])):float(r['gap']) for r in work}
    eligible={(r['group'],r['id'],r['limit']):r for r in selected if int(r['eligible'])}
    paired=defaultdict(dict)
    for r in data:
        key=(r['group'],r['id'],r['limit'])
        m=r['method']
        assert int(eligible[key][m])==int(r['size']) and m not in paired[key]
        assert lookup[key[0],key[1],m,int(r['size'])]==float(r['gap'])
        paired[key][m]=r
    assert set(paired)==set(eligible)
    out=[]
    for t in ('0.25','0.5'):
        cases=[v for k,v in paired.items() if k[2]==t]
        for m in methods:
            r=dict(limit=t,method=m,count=len(cases))
            for col in metrics:
                r[col]=median(float(v[m][col]) for v in cases)
                r[col+'_wins']=sum(float(v[m][col])<float(v['fv'][col])-1e-12 for v in cases)
            out.append(r)
    return out
