"""Human-only comparison. It does not evaluate a new audiovisual model."""
from pathlib import Path
from collections import defaultdict
import numpy as np
import sys,json,csv
here=Path(__file__).resolve().parent
def collect(p):
    from openpyxl import load_workbook
    base=here.parent/'analysis/inputs'
    def samples(key):return json.loads((base/f'manifest_{key}.json').read_text())['samples']
    out={}
    dev={r['clip_id']:r for r in samples('crema') if r['split']!='test'}
    tbl=defaultdict(dict)
    with (p/'CREMA-D数据集/tabulatedVotes.csv').open(encoding='utf-8-sig') as h:
        for r in csv.DictReader(h):
            if r['fileName'] in dev:tbl[r['fileName']][int(r[''])//100000]=[int(r[c]) for c in 'ADFHNS']
    assert len(tbl)==6296 and all(t[3]==dev[k]['votes'] for k,t in tbl.items())
    out['CREMA']=[[k,k[:4],k.split('_')[2],t[1],t[2],t[3]] for k,t in sorted(tbl.items())]
    wb=load_workbook(p/'RAVDESS数据集/pone.0196391.s008.xlsx',read_only=True,data_only=True)
    for name,N in [('Speech',1440),('Song',1012)]:
        keys=list(range(1,10)) if name=='Speech' else [1,2,3,4,5,6,9]
        clip=defaultdict(dict)
        for r in wb[name+'_EmoCategory'].iter_rows(min_row=4,values_only=True):
            assert r[2]==name and r[1] in ('AO','VO','AV')
            k='01-'+Path(r[0]).stem[3:]
            assert r[1] not in clip[k] and r[14]==int(k[-2:])
            c=[r[15:].count(z) for z in keys]
            assert sum(c)==10
            clip[k][r[1]]=c
        assert len(clip)==N and all(len(t)==3 for t in clip.values())
        out[name]=[[k,k[-2:],k.split('-')[2],t['AO'],t['VO'],t['AV']] for k,t in sorted(clip.items())]
        for tag in (['speech'] if name=='Speech' else ['pilot','song']):
            assert all(clip[r['clip_id']]['AV']==r['votes'] for r in samples(tag))
    wb.close()
    (here/'modality_votes.json').write_text(json.dumps(out,separators=(',',':')),encoding='utf8')
def audit(rows):
    ids,act,script,a,v,c=zip(*rows)
    c=np.asarray(c);act=np.array(act)
    w=c.argmax(1);i=np.arange(len(c))
    def unit(x):return x/x.sum(1,keepdims=True).clip(1e-16)
    m=unit(np.array(a)+.5);n=unit(np.array(v)+.5)
    L=[]
    for z in [m,n,(m+n)/2]:
        z=z.copy();z[i,w]=0
        L.append(-np.log(unit(z).clip(1e-16)))
    L=np.stack(L,axis=1)
    anchor=c[i,w]
    valid=((c==anchor[:,None]).sum(1)==1)&(c.sum(1)>anchor)
    q=c.copy();q[i,w]=0;q=unit(q)
    groups=defaultdict(list)
    for j in np.flatnonzero(valid):groups[w[j],tuple(sorted(c[j])),script[j]].append(j)
    inner=[np.asarray(x) for x in groups.values() if len(x)>1]
    use=np.concatenate(inner)
    variable=sum(len(x) for x in inner if np.any(q[x]!=q[x[0]]))
    def value(drop):
        keep=act!=drop
        N=0
        vals=np.zeros(3)
        for x in inner:
            y=x[keep[x]]
            if len(y)<2:continue
            Q=q[y];N+=len(y)
            vals+=((Q.mean(0)-Q)[:,None,:]*L[y]).sum((0,2))
        return vals/N
    effects=value('none')
    loo=np.array([value(s) for s in sorted(set(act))])
    actual=(L[use]*q[use,None,:]).sum(2).mean(0)
    return {'all':len(ids),'actors':len(set(act)),'eligible':int(valid.sum()),'matched':len(use),
            'variable_targets':variable,'groups':len(inner),'matched_actors':len(set(act[use])),
            'own':actual.tolist(),'expected':(actual+effects).tolist(),'gain':effects.tolist(),
            'min_loo':loo.min(0).tolist(),'max_loo':loo.max(0).tolist()}
if __name__=='__main__':
    if len(sys.argv)>1:collect(Path(sys.argv[1]))
    obs=json.loads((here/'modality_votes.json').read_text())
    report={name:audit(rows) for name,rows in obs.items()}
    print(json.dumps(report,indent=2))
    (here/'modalities.json').write_text(json.dumps(report,indent=2),encoding='utf8')
