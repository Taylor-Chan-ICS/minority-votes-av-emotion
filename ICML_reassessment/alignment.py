"""Post-hoc attribution at the level of scores. Does not alter training."""
from evaluate import root,D,dev,folds,read,paired,scores,sm
from collections import defaultdict
from itertools import permutations
import csv,json
import numpy as np

def decompose(y,log,folds,extra=None):
    i=np.arange(len(y));w=y.argmax(1)
    eligible=((y==y.max(1,keepdims=True)).sum(1)==1)&(y.max(1)<y.sum(1))
    alt=y.astype('d');alt[i,w]=0;alt/=alt.sum(1,keepdims=True).clip(1)
    G=defaultdict(list)
    for j in np.where(eligible)[0]:
        G[folds[j],w[j],tuple(sorted(y[j])),None if extra is None else extra[j]].append(j)
    M=alt.copy()
    for g in G.values():M[g]=alt[g].mean(0)
    p=sm(log);p[i,w]=0;p/=p.sum(1,keepdims=True)
    nll=-np.log(p.clip(1e-20))
    obs=np.sum(alt*nll,axis=1)
    exp=np.sum(M*nll,axis=1)
    cov=0.;var=0.
    for g in G.values():
        if len(g)<2:continue
        Q=alt[g]-M[g];Z=log[g]-log[g].mean(0)
        cov+=(Q*Z).sum()
        var+=np.sum((Q.T@Q)*(Z.T@Z))/(len(g)-1)
    a=lambda v:float(np.mean(v[eligible]))
    assert abs(cov/eligible.sum()-a(exp-obs))<1e-10
    assert abs(a(obs)-np.nanmean(scores(log,y)['conditional']))<1e-10
    return dict(eligible=int(eligible.sum()),matched=sum(len(g) for g in G.values() if len(g)>1),
                observed=a(obs),pooled=a(exp),alignment=a(exp-obs),permutation_sd=float(np.sqrt(var)/eligible.sum()))
def verify():
    rng=np.random.default_rng(1987)
    for n in range(2,8):
        X=rng.random((n,5));Z=rng.normal(size=X.shape)
        X/=X.sum(1,keepdims=True)
        X-=X.mean(0);Z-=Z.mean(0)
        v=[np.sum(X[list(p)]*Z) for p in permutations(range(n))]
        assert abs(np.mean(v))<1e-10
        assert abs(np.var(v)-np.sum((X.T@X)*(Z.T@Z))/(n-1))<1e-10
def main():
    verify()
    ids=sorted(dev)
    f={a:i for i,F in enumerate(folds) for a in F}
    a=np.asarray([dev[k]['group_id'] for k in ids])
    fold=np.asarray([f[t] for t in a])
    y=np.asarray([dev[k]['votes'] for k in ids])
    Z={}
    for tag in ['real','shuffle','matched_prior']:
        with (D/f'cv_oof_{tag}.csv').open(encoding='utf-8-sig') as h:
            x={r['clip_id']:r for r in csv.DictReader(h)}
        assert set(x)==set(ids)
        assert np.array_equal(y,[json.loads(x[k]['vote_counts']) for k in ids])
        Z['primary_'+tag]=np.log(np.asarray([json.loads(x[k]['probabilities']) for k in ids]))
    for tag in ['AV','SLS','SM','V','A']:
        d=[np.load(root/'fits'/f'{tag}{j}.npz') for j in range(4)]
        s=np.argsort(np.concatenate([r['ids'] for r in d]))
        assert np.array_equal(np.concatenate([r['ids'] for r in d])[s],ids)
        for j,arm in enumerate(d[0]['arms']):
            Z[tag+'_'+arm]=np.vstack([r['logit'][j].astype('d').mean(0) for r in d])[s]
    ans={}
    for key,extra in [('histogram',None),('strict',[tuple(k.split('_')[1:3]) for k in ids])]:
        stats={k:decompose(y,z,fold,extra) for k,z in Z.items()}
        stats['AV_average']={m:float(np.mean([stats['AV_perm'+str(i)][m] for i in (101,202,303)]))
            for m in ['observed','pooled','alignment']}
        ans[key]=stats
        for key2 in ['primary_real','primary_shuffle','AV_paired','AV_average','AV_mean','SLS_paired','SM_mean']:
            print(key,key2,*(round(stats[key2][m],6) for m in ['observed','pooled','alignment']))
    assert ans['histogram']['primary_real']['matched']==4604
    assert ans['strict']['primary_real']['matched']==1910
    from assignment import assignment
    ans['assignment']=assignment(ids,y,Z,fold,a)
    t={k:scores(z,y) for k,z in Z.items()}
    ans['interaction']={m:paired((t['SLS_paired'][m]-t['SM_mean'][m])-(t['AV_paired'][m]-t['AV_mean'][m]),a)
                        for m in t['AV_paired']}
    print('interaction',ans['interaction']['conditional'])
    (root/'alignment.json').write_text(json.dumps(ans,indent=2,allow_nan=False),encoding='utf8')
if __name__=='__main__':main()
