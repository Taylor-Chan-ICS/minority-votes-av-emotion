"""Scores each out-of-fold prediction exactly once per panel direction."""
from pathlib import Path
import numpy as np, csv, json
root=Path(__file__).resolve().parent
D=root.parent/'analysis/inputs'
def read(f):return json.loads(f.read_text(encoding='utf8'))
dev={i['clip_id']:i for i in read(D/'manifest_crema.json')['samples'] if i['split']!='test'}
panels=read(root/'panels.json')['counts']
folds=read(D/'cv_config.json')['folds']
out={'metrics':{},'contrasts':{},'runs':{},'crossed':[],'by_fold':{},'permutation':{}}
def sm(x):
    p=np.exp(x-x.max(-1,keepdims=True));return p/p.sum(-1,keepdims=True)
def scores(z,y):
    p=sm(z)
    q=y/y.sum(1,keepdims=True)
    i=np.arange(len(y));top=np.argsort(-y,axis=1,kind='stable')
    w=top[:,0];r=top[:,1];u=y[i,w]>y[i,r]
    unique=u&(y[i,r]>y[i,top[:,2]])
    a=np.argsort(-p,axis=1,kind='stable')
    pair=np.all(np.sort(top[:,:2])==np.sort(a[:,:2]),axis=1)
    ce=-(q*np.log(p)).sum(1)
    brier=((q-p)**2).sum(1)
    v=u&(y[i,r]>0)
    p[i,w]=0;q[i,w]=0
    p/=p.sum(1,keepdims=True)
    q/=q.sum(1,keepdims=True).clip(1e-15)
    alt=-(q*np.log(p.clip(1e-20))).sum(1)
    return dict(ce=ce,brier=brier,conditional=np.where(v,alt,np.nan),
        top1=np.where(u,w==a[:,0],np.nan),pair=np.where(unique,pair,np.nan))
def paired(x,a):
    ok=np.isfinite(x);x=x[ok];a=a[ok]
    actors,b=np.unique(a,return_inverse=True)
    ct=np.bincount(b);ss=np.bincount(b,weights=x)
    h=np.random.default_rng(20261213).integers(len(actors),size=(10000,len(actors)))
    boot=ss[h].sum(1)/ct[h].sum(1)
    return {'n':len(x),'delta':float(x.mean()),'interval':np.percentile(boot,[2.5,97.5]).tolist(),
            'actor_mean':float((ss/ct).mean()),'negative':int((ss<0).sum())}
def collect(mode):
    logits=[];Y=[];ids=[];fold=[]
    for f,F in enumerate(folds):
        data=np.load(root/'fits'/f'{mode}{f}.npz')
        names=data['ids'].tolist()
        assert names==sorted(k for k in dev if dev[k]['group_id'] in F)
        target=[panels[k][1] if mode=='AB' else panels[k][0] if mode=='BA' else dev[k]['votes'] for k in names]
        assert np.array_equal(data['votes'],target)
        assert data['seeds'].tolist()==[13,37,71]
        if f==0:arms=data['arms'].tolist()
        assert arms==data['arms'].tolist()
        stats=json.loads(str(data['stats']))
        assert stats['n']==6296-len(names)
        assert all(len(loss)==3 and all(len(r)==9 for r in loss) for loss in json.loads(str(data['history'])).values())
        out['runs'][mode+str(f)]={'npar':int(data['npar']),'arms':arms,**stats}
        logits.append(data['logit'].astype('d'));Y.extend(target);ids.extend(names);fold.extend([f]*len(names))
    assert len(ids)==len(set(ids))==6296
    actor=np.array([dev[k]['group_id'] for k in ids])
    y=np.array(Y);fold=np.array(fold)
    L=np.concatenate(logits,axis=2)
    metrics={arm:scores(z.mean(0),y) for arm,z in zip(arms,L)}
    if mode=='AV':
        perm=[metrics[k] for k in arms if k.startswith('perm')]
        metrics['shuffle']={k:np.mean([v[k] for v in perm],axis=0) for k in perm[0]}
        for ix,seed in enumerate([13,37,71]):
            real=scores(L[0,ix],y)['conditional']
            mean=scores(L[1,ix],y)['conditional']
            for a,arm in enumerate(arms):
                if arm.startswith('perm'):
                    r=scores(L[a,ix],y)['conditional']
                    out['crossed'].append([seed,arm,float(np.nanmean(real-r)),float(np.nanmean(real-mean)),float(np.nanmean(mean-r))])
    return actor,fold,metrics
def report(mode,a,f,m):
    out['metrics'][mode]={k:{z:[int(np.isfinite(x).sum()),float(np.nanmean(x))] for z,x in v.items()} for k,v in m.items()}
    pairs=[('paired',k) for k in m if k!='paired']
    if 'mean' in m and 'perm101' in m:pairs.append(('mean','shuffle' if mode=='AV' else 'perm101'))
    if mode=='AV':pairs.append(('half','mean'))
    for u,v in pairs:
        name=mode+'_'+u+'-'+v
        out['contrasts'][name]={z:paired(m[u][z]-m[v][z],a) for z in m[u]}
        d=m[u]['conditional']-m[v]['conditional']
        out['by_fold'][name]=[float(np.nanmean(d[f==j])) for j in range(4)]
        c=out['contrasts'][name]['conditional']
        print(name,c['n'],round(c['delta'],6),np.round(c['interval'],6),c['negative'])
def main():
    store={}
    for mode in ('AV','AB','BA','V','A','SLS'):
        store[mode]=collect(mode)
        report(mode,*store[mode])
    a,f,m=store['AB']
    b,g,n=store['BA']
    assert np.array_equal(a,b) and np.array_equal(f,g)
    both={k:{z:np.r_[x,n[k][z]] for z,x in val.items()} for k,val in m.items()}
    report('cross',np.r_[a,b],np.r_[f,g],both)
    for metric in ['conditional','ce','top1','pair']:
        def contrast(mode):
            t=store[mode][2]
            return t['paired'][metric]-t['mean'][metric]
        for k in ['V','A']:
            out['contrasts'].setdefault('AV_effect_minus_'+k,{})[metric]=paired(contrast('AV')-contrast(k),a)
    out['total_fits']=sum(len(r['arms'])*3 for r in out['runs'].values())
    assert out['total_fits']==240
    a,f,sm_m=collect('SM')
    a1,f1,sls=store['SLS']
    assert np.array_equal(a,a1) and np.array_equal(f,f1)
    report('extra',a,f,{'paired':sls['paired'],'mean':sm_m['mean'],'soft':store['AV'][2]['paired']})
    out['total_fits']=sum(len(r['arms'])*3 for r in out['runs'].values())
    assert out['total_fits']==252
    out['sls_by_seed']=[]
    for s,seed in enumerate([13,37,71]):
        t=[]
        for mode in ('SLS','SM','AV'):
            d=[np.load(root/'fits'/f'{mode}{f}.npz') for f in range(4)]
            assert all(a0['arms'][0]==('mean' if mode=='SM' else 'paired') for a0 in d)
            z=np.vstack([a0['logit'][0,s] for a0 in d]).astype('d')
            y=np.vstack([a0['votes'] for a0 in d])
            t.append(scores(z,y)['conditional'])
        out['sls_by_seed'].append([seed,float(np.nanmean(t[0]-t[1])),float(np.nanmean(t[0]-t[2]))])
    (root/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')
    with (root/'results.csv').open('w',newline='',encoding='utf8') as h:
        wr=csv.writer(h);wr.writerow(['mode','arm','conditional_n','conditional_ce','all','ce','brier','unique','top1','pair_n','pair'])
        for k,m in out['metrics'].items():
            for arm,v in m.items():wr.writerow([k,arm,*v['conditional'],*v['ce'],v['brier'][1],*v['top1'],*v['pair']])
if __name__=='__main__':main()
