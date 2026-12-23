"""Full crossing of train-panel and score-panel, including exact vote thinning."""
from evaluate import root, panels, paired, dev, folds, read, sm
from functools import lru_cache
from itertools import product
import json, math
import numpy as np
@lru_cache(None)
def target(row,k):
    c=np.asarray(row);n=int(sum(row))
    mass=0.
    t=np.zeros((6,6))
    for y in product(*(range(v+1) for v in row)):
        if sum(y)!=k: continue
        prob=math.prod(math.comb(a,b) for a,b in zip(row,y))/math.comb(n,k)
        mass+=prob
        if y.count(max(y))!=1 or max(y)==k:continue
        w=y.index(max(y)); alt=np.asarray(y);alt[w]=0
        t[w]+=prob*alt/alt.sum()
    assert abs(mass-1)<1e-9
    return t
def load(mode):
    L=[];ids=[]
    for i in range(4):
        d=np.load(root/'fits'/f'{mode}{i}.npz')
        assert d['arms'].tolist()[:2]==['paired','mean']
        L.append(d['logit'][:2].astype('d').mean(1));ids.extend(d['ids'].tolist())
    p=sm(np.concatenate(L,axis=1))
    return ids,np.log1p(-p)[:,:,:,None]-np.log(p)[:,:,None,:]
def analyze():
    ids,L=load('AV');ids_a,A=load('AB');ids_b,B=load('BA')
    assert ids==ids_a==ids_b
    counts=np.array([panels[i] for i in ids])
    acts=np.array([dev[i]['group_id'] for i in ids])
    a=np.r_[acts,acts]
    _,inv=np.unique(a,return_inverse=True)
    ix=np.random.default_rng(20261213).integers(77,size=(10000,77))
    result={}
    for label in ['observed','equal']:
        size=counts.sum(2)
        if label=='equal': size=np.repeat(size.min(1,keepdims=True),2,axis=1)
        W=np.stack([target(tuple(row),int(k)) for rows,ks in zip(counts.transpose(1,0,2),size.T) for row,k in zip(rows,ks)])
        weights=W.sum((1,2))
        total=weights.sum()
        den=np.bincount(inv,weights=weights)[ix].sum(1)
        def interval(num):
            boot=np.bincount(inv,weights=num)[ix].sum(1)/den
            return dict(delta=float(num.sum()/total),ci=np.percentile(boot,[2.5,97.5]).tolist())
        ans={'effective_count':float(total),'nonzero':int(sum(weights>0)),'mean_votes':float(size.mean())}
        gap={}
        for setting,l in [('same',np.concatenate((A,B),axis=1)),('other',np.concatenate((B,A),axis=1)),('full',np.concatenate((L,L),axis=1))]:
            err=(l*W[None,:,:,:]).sum((2,3))
            gap[setting]=err[0]-err[1]
            ans[setting]=dict(paired=float(err[0].sum()/total),mean=float(err[1].sum()/total),**interval(gap[setting]))
        ans['other_minus_same']=interval(gap['other']-gap['same'])
        ans['full_minus_other']=interval(gap['full']-gap['other'])
        result[label]=ans
    chk=read(root/'results.json')['contrasts']['cross_paired-mean']['conditional']
    assert abs(chk['delta']-result['observed']['other']['delta'])<1e-12
    return result
if __name__=='__main__':
    results=analyze()
    print(json.dumps(results,indent=2))
    (root/'viewer.json').write_text(json.dumps(results,indent=2),encoding='utf8')
