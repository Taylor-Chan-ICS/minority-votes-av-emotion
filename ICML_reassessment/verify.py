"""Independent score, split, feature, and replay checks. Use Python without -O."""
import numpy as np
import sys, json, argparse, csv, hashlib, math
from pathlib import Path
from collections import Counter,defaultdict
assert __debug__
root=Path(__file__).resolve().parent
def load(n):return json.loads((root/n).read_text(encoding='utf8'))
def near(a,b):assert abs(a-b)<1.e-10,(a,b)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,default=root/'cache')
    p.add_argument('--compare',type=Path)
    p.add_argument('--skip-cache',action='store_true')
    arg=p.parse_args()
    m=load('../analysis/inputs/manifest_crema.json')['samples']
    folds=load('../analysis/inputs/cv_config.json')['folds']
    a=[t for f in folds for t in f]
    d={i['clip_id']:i for i in m if i['split']!='test'}
    assert len(a)==len(set(a))==77 and set(a)=={i['group_id'] for i in d.values()}
    assert not set(a).intersection(i['group_id'] for i in m if i['split']=='test')
    ids=sorted(d)
    assert len(ids)==6296
    votes=load('panels.json')
    P=np.array([votes['counts'][k] for k in ids])
    assert P.shape==(6296,2,6) and P.sum()==60709 and P.sum(2).min()>0
    assert P.sum((0,2)).tolist()==[30335,30374] and votes['panel_sizes']==[1222,1221]
    assert np.array_equal(P.sum(1),[d[k]['votes'] for k in ids])
    print('PASS - development actors, count vectors and 60,709 panel votes')
    if not arg.skip_cache:
        frames=0
        for i in range(0,len(ids),128):
            keys=ids[i:i+128]
            with np.load(arg.cache/('x%04d_%04d.npz'%(i,len(keys)))) as z:
                assert keys==z['ids'].tolist() and np.all(z['sr']==44100)
                assert np.all(z['frames']>0) and np.all(z['nsamp']>0)
                for name,w in [('video',2576),('audio',576)]:
                    x=z[name];assert x.shape==(len(keys),w) and np.isfinite(x).all()
                frames+=z['detected'].sum()
        assert frames==25183
        print('PASS - all 50 cache shards, 6,296 clips and 25,183 detected faces')
    r=load('results.json')
    N=0;rep=0
    for key,v in r['runs'].items():
        f=int(key[-1]);mode=key[:-1]
        names=sorted(k for k in d if d[k]['group_id'] in folds[f])
        h=np.load(root/'fits'/(key+'.npz'))
        assert h['ids'].tolist()==names and h['seeds'].tolist()==[13,37,71]
        assert h['arms'].tolist()==v['arms']
        assert h['logit'].shape==(len(v['arms']),3,len(names),6) and np.isfinite(h['logit']).all()
        assert int(h['npar'])=={'V':85926,'A':21926}.get(mode,106502)
        y=h['votes']
        assert np.array_equal(y,[votes['counts'][k][1 if mode=='AB' else 0] if mode in ('AB','BA') else d[k]['votes'] for k in names])
        hst=json.loads(str(h['history']))
        assert list(hst)==v['arms'] and len(names)+v['n']==len(d)
        assert math.ceil(v['n']/128)*9==[333,342,342,342][f]
        for trace in hst.values():
            assert np.shape(trace)==(3,9) and np.isfinite(trace).all()
            N+=3
        if arg.compare is not None:
            with np.load(arg.compare/(key+'.npz')) as n:
                assert all(np.array_equal(h[k],n[k]) for k in ('ids','arms','votes','seeds','history','logit')),key
                rep+=3*len(v['arms'])
    assert r['total_fits']==N==252 and len(r['runs'])==28
    if arg.compare is not None:assert rep==N;print('PASS - identical histories and logits for all retrained heads')
    print('PASS - 252 fitted heads, 28 files, disjoint actors, seed and epoch counts')
    for mode,slot,ref,arm in [('AV',0,'AV','paired'),('AV',1,'AV','mean'),('SLS',0,'extra','paired'),('SM',0,'extra','mean')]:
        al=[];fu=[];hit=[];pairs=[]
        for f in range(4):
            h=np.load(root/'fits'/f'{mode}{f}.npz')
            for x,c in zip(h['logit'][slot].astype(float).mean(0),h['votes'].tolist()):
                idx=sorted(range(6),key=lambda j:-c[j]);w,t,u=idx[:3]
                ns=sorted(range(6),key=lambda j:-x[j])
                ce=lambda js: math.log(sum(math.exp(x[k]) for k in js))-sum(c[k]*x[k] for k in js)/sum(c[k] for k in js)
                fu.append(ce(idx))
                if c[w]>c[t]:
                    hit.append(w==ns[0])
                    if c[t]>0:al.append(ce(idx[1:]))
                    if c[t]>c[u]:pairs.append(set(idx[:2])==set(ns[:2]))
        for k,l,n in [('conditional',al,5006),('ce',fu,6296),('top1',hit,5956),('pair',pairs,3894)]:
            assert len(l)==n
            near(sum(l)/n,r['metrics'][ref][arm][k][1])
    print('PASS - independent log-sum-exp and ordered-count calculations for 4 focal targets')
    G=load('alignment.json')
    for m,v in G['histogram'].items():
        near(v['pooled']-v['alignment'],v['observed'])
    W=G['assignment']
    assert (W['pairs'],W['clips'],W['groups'],W['actors'])==(989,1189,449,77)
    assert [W['arms'][k]['total'] for k in ['primary_real','primary_shuffle','AV_paired','AV_mean','SLS_paired','SM_mean']]==[634,620,624,619,627,618]
    e=r['contrasts']
    near(G['interaction']['conditional']['delta'],e['extra_paired-mean']['conditional']['delta']-e['AV_paired-mean']['conditional']['delta'])
    near(load('viewer.json')['observed']['other']['delta'],e['cross_paired-mean']['conditional']['delta'])
    assert [z['matched'] for z in load('modalities.json').values()]==[4621,940,644]
    print('PASS - alignment, assignment, interaction, viewer crossover and human-only coverage')
if __name__=='__main__':main()
