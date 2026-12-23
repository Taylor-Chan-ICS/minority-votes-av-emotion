"""Temporally fixed, training-free paired assignment diagnostic."""
from itertools import combinations
from collections import defaultdict
import numpy as np
def assignment(ids,y,Z,fold,actor):
    groups=defaultdict(list)
    for j,(k,v) in enumerate(zip(ids,y)):
        w=v.argmax()
        if (v==v.max()).sum()!=1 or v.max()==v.sum():continue
        assert k.split('_')[0]==actor[j]
        groups[(fold[j],w,tuple(sorted(v)),tuple(k.split('_')[1:]))].append(j)
    ix=[(a,b,i) for i,js in enumerate(groups.values()) for a,b in combinations(js,2)
        if actor[a]!=actor[b] and np.any(y[a]!=y[b])]
    a,b,g=np.array(ix).T
    w=y.argmax(1)
    assert (w[a]==w[b]).all() and np.all(np.sort(y[a])==np.sort(y[b]))
    q=y.astype('d')
    q[np.arange(len(y)),w]=0
    q/=q.sum(1,keepdims=True).clip(1.)
    used=np.unique(np.r_[a,b]);actors=np.unique(actor[used])
    info=dict(clips=len(used),actors=len(actors),pairs=len(ix),groups=len(np.unique(g)),
              folds=np.bincount(fold[a]).tolist(),max_per_clip=int(np.bincount(np.r_[a,b]).max()))
    values={}
    def frac(d):return np.where(abs(d)<1e-12,.5,(d>0).astype(float))
    for k,z in Z.items():
        d=((q[a]-q[b])*(z[a]-z[b])).sum(1)
        values[k]=frac(d)
        mask=w[:,None]==np.arange(6)
        z0=np.where(mask,-np.inf,z)
        logp=np.where(mask,0,z0-np.logaddexp.reduce(z0,axis=1)[:,None])
        own=-(q[a]*logp[a]+q[b]*logp[b]).sum(1)
        other=-(q[b]*logp[a]+q[a]*logp[b]).sum(1)
        assert np.allclose(d,other-own,atol=1e-11)
        assert np.array_equal(values[k],frac(d/1.1))
    values['AV_average']=np.mean([values['AV_perm'+str(i)] for i in [101,202,303]],axis=0)
    def report(v):
        loo=[v[(actor[a]!=t)&(actor[b]!=t)].mean() for t in actors]
        cnt=np.bincount(g)
        return dict(rate=float(v.mean()),total=float(v.sum()),macro=float(np.mean(np.bincount(g,weights=v)[cnt>0]/cnt[cnt>0])),
                    by_fold=[float(v[fold[a]==i].mean()) for i in range(4)],loo=[float(min(loo)),float(max(loo))])
    info['arms']={k:report(v) for k,v in values.items()}
    info['differences']={x+'__'+u:report(values[x]-values[u]) for x,u in [
        ('primary_real','primary_shuffle'),('primary_real','primary_matched_prior'),('AV_paired','AV_mean'),
        ('AV_paired','AV_average'),('SLS_paired','SM_mean'),('SLS_paired','AV_paired')]}
    print('assignment',len(ix),len(used),len(actors),info['groups'])
    return info
