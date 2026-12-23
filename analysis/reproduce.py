"""Recompute paper tables from archived clip-level predictions. Python 3.11+, NumPy 2.
AI assistance: Codex. Checks include manifest alignment, prediction normalization,
fold assignment, exact permutation counts and the additive cross-entropy identity.
"""
from pathlib import Path
import csv, json, hashlib
from collections import defaultdict, Counter
import numpy as np
root=Path(__file__).resolve().parent
D=root/'inputs'
def read(n):
    return json.loads((D/(n+'.json')).read_text(encoding='utf-8-sig'))
def group(v):
    a=np.asarray(v)
    return tuple(np.flatnonzero(a==a.max())),tuple(sorted(v))
folds=read('cv_config')['folds']
foldmap={s:f for f,ss in enumerate(folds) for s in ss}
assert len(foldmap)==77==sum(map(len,folds))
audit=read('cv_fold_audit')
man={k:read('manifest_'+k)['samples'] for k in ('crema','speech','pilot','song','msp')}
s=man['crema']
res={'splits':{},'exchange':[],'tables':{},'estimands':{},'matches':{},'cases':{}}
for k,S in man.items():
    res['splits'][k]={t:[sum(i['split']==t for i in S),len(set(i['group_id'] for i in S if i['split']==t))] for t in {i['split'] for i in S}}
    assert len(set(i['group_id'] for i in S))==sum(v[1] for v in res['splits'][k].values())
assert {i['group_id'] for i in man['song']}.isdisjoint({i['group_id'] for i in man['pilot']})
for f,F in enumerate(folds):
    train=[i for t in ['train','val'] for i in sorted(s,key=lambda x:x['clip_id']) if i['split']==t and i['group_id'] not in F]
    groups=defaultdict(list)
    for i in train:
        groups[group(i['votes'])].append(tuple(i['votes']))
    exp=sum(len(g)-sum(n*n for n in Counter(g).values())/len(g) for g in groups.values())
    change=[]
    for sd in [13,37,71]:
        rng=np.random.default_rng(sd)
        ct=sum(sum(g[j]!=g[b] for j,b in enumerate(rng.permutation(len(g)))) for g in groups.values())
        ref=audit[str(f)]['shuffle']['training'][str(sd)]['targets']
        assert ct==ref['changed_targets'] and ref['changed_top_classes']==0,(f,sd,ct,ref)
        change.append(ct)
    res['exchange'].append(dict(train=len(train),groups=len(groups),expected=exp,changed=change))
def load(name,m='crema',subset='test'):
    with (D/(name+'.csv')).open(encoding='utf-8-sig') as fh:
        rows=sorted(csv.DictReader(fh),key=lambda r:r['clip_id'])
    ids=[i['clip_id'] for i in rows]
    actors=np.array([i['speaker_id'] for i in rows])
    y=np.array([json.loads(i['vote_counts']) for i in rows])
    pred=np.array([json.loads(i['probabilities']) for i in rows])
    ref={i['clip_id']:i for i in man[m] if (i['split']!='test' if subset=='cv' else i['split']=='test')}
    assert len(ref)==len(set(ids))==len(rows),(name,len(ref),len(rows))
    assert all(str(ref[i]['group_id'])==a and list(b)==ref[i]['votes'] for i,a,b in zip(ids,actors,y)),name
    assert np.all(pred>=0) and np.max(abs(pred.sum(1)-1))<1e-5
    return ids,actors,y,pred/pred.sum(1,keepdims=True)
def score(name,m='crema',subset='test'):
    ids,actors,y,p=load(name,m,subset)
    n=len(p)
    ii=np.arange(n)
    q=y/y.sum(1,keepdims=True)
    rank=np.argsort(-y,axis=1,kind='stable')
    pr=np.argsort(-p,axis=1,kind='stable')
    w=rank[:,0]
    v=rank[:,1]
    u=y[ii,w]>y[ii,v]
    minority=y.sum(1)-y[ii,w]
    valid=u&(minority>0)
    runner=valid&(y[ii,v]>y[ii,rank[:,2]])
    d=1-q[ii,w]
    qtail,pred=q.copy(),p.copy()
    qtail[ii,w]=0
    pred[ii,w]=0
    qtail/=np.maximum(1e-16,qtail.sum(1,keepdims=True))
    pred/=np.maximum(1e-16,pred.sum(1,keepdims=True))
    log=lambda x:np.log(np.maximum(1e-16,x))
    ce=-(q*log(p)).sum(1)
    l_cond=-(qtail*log(pred)).sum(1)
    mass=-(1-d)*log(p[ii,w])-d*log(1-p[ii,w])
    assert np.allclose(ce,mass+d*l_cond,atol=1e-7)
    metrics={'CE':ce,'Brier':((p-q)**2).sum(1),'acc':np.where(u,pr[:,0]==w,np.nan),
        'mass_MAE':np.where(u,abs(p[ii,w]-q[ii,w]),np.nan),
        'mCE':np.where(valid,l_cond,np.nan),'mass_term':mass,'tail_term':d*l_cond,
        'raw_second':np.where(runner,pr[:,1]==v,np.nan),
        'conditional_second':np.where(runner,pred.argmax(1)==v,np.nan),
        'pair':np.where(runner,(np.sort(pr[:,:2],axis=1)==np.sort(rank[:,:2],axis=1)).all(1),np.nan)}
    res['tables'][name]={k:[float(np.nanmean(x)),int(np.isfinite(x).sum()),float(np.nansum(x))] for k,x in metrics.items()}
    return metrics,actors,ids,y,qtail,-log(pred),p,minority
def compare(name,d,a,seed=20261213):
    ok=np.isfinite(d)
    d,a=d[ok],a[ok]
    uniq,b=np.unique(a,return_inverse=True)
    nums=np.bincount(b,weights=d)
    dens=np.bincount(b)
    idx=np.random.default_rng(seed).integers(len(uniq),size=(10000,len(uniq)))
    means=nums[idx].sum(1)/dens[idx].sum(1)
    res['estimands'][name]=dict(n=len(d),actors=len(uniq),mean=float(d.mean()),ci=np.percentile(means,[2.5,97.5]).tolist(),
       actor_mean=float((nums/dens).mean()),negative=int((nums<0).sum()),positive=int((nums>0).sum()))
R,A,ids,Y,Q,L,P,M=score('cv_oof_real',subset='cv')
S,_,_,_,_,LS,PS,_=score('cv_oof_shuffle',subset='cv')
H=score('cv_oof_matched_prior',subset='cv')[0]
X=score('oof_adaptive',subset='cv')[0]
C=score('oof_fixed',subset='cv')[0]
std=score('oof_standard',subset='cv')
assert np.max(abs(std[6]-P))<1e-6
for k in R:
    compare(k,R[k]-S[k],A)
    compare('prior_'+k,R[k]-H[k],A)
    compare('weight_'+k,X[k]-C[k],A)
fold=np.array([foldmap[a] for a in A])
diff=R['mCE']-S['mCE']
for f in range(4):
    compare('fold'+str(f+1),diff[fold==f],A[fold==f])
for i in range(1,4):
    ok=np.minimum(3,M)==i
    compare('m'+str(i),diff[ok],A[ok])
def part(n):return np.array([i.split('_')[n] for i in ids])
for col in [1,2]:
    for item in sorted(set(part(col))):
        ok=part(col)!=item
        compare('drop_'+item,diff[ok],A[ok])
prompt=np.array(['ANG','DIS','FEA','HAP','NEU','SAD'])[Y.argmax(1)]==part(2)
for j in [False,True]:
    ok=prompt==j
    compare('prompt_agrees_'+str(j),diff[ok],A[ok])
# Post-hoc matched comparisons of frozen out-of-fold predictions. All pairs
# within a group are equally likely for each eligible focal clip.
for label,extra in [('base',[]),('sentence',[part(1)]),('instruction',[part(2)]),
                    ('both',[part(1),part(2)]),('actor',[A]),('actor_prompt',[A,part(2)])]:
    g=defaultdict(list)
    for i in np.flatnonzero(np.isfinite(diff)):
        g[(fold[i],group(Y[i]),*(x[i] for x in extra))].append(i)
    g=[v for v in g.values() if len(v)>1]
    ix=np.concatenate(g)
    other=np.vstack([(Q[v].sum(0)-Q[v])/(len(v)-1) for v in g])
    own=(Q[ix]*(L[ix]-LS[ix])).sum(1)
    cross=(other*(L[ix]-LS[ix])).sum(1)
    res['matches'][label]=dict(groups=len(g),clips=len(ix),different=int(np.any(np.abs(Q[ix]-other)>1e-8,axis=1).sum()),
        own=float(own.mean()),other=float(cross.mean()),interaction=float((own-cross).mean()))
def examples(names,ic,y,r,b):
    for name in names:
        if name in ic:
            i=ic.index(name)
            res['cases'][name]={'votes':y[i].tolist(),'model':r[i].tolist(),'control':b[i].tolist()}
examples(['1066_MTI_SAD_XX','1026_MTI_SAD_XX','1045_DFA_HAP_XX'],ids,Y,P,PS)
for name in ['hard','uniform','prior','matched','matched_prior','shuffle','real']:
    score('hist_'+name)
for name in ['gate_fixed','gate_adaptive','gate_vote_supervised','s2d','cal']:
    v=score(name)
    if name=='s2d': base=v
    if name=='gate_vote_supervised': ung=v
    if name=='cal':
        examples(['1087_ITH_HAP_XX'],v[2],v[3],v[6],base[6])
        assert np.array_equal(v[6].argmax(1),ung[6].argmax(1))
        res['switches']=[int(np.nansum((v[0]['acc']-base[0]['acc'])==k)) for k in [1,-1]]
        for k in ['CE','Brier','mass_MAE']:
            compare('cal_'+k,v[0][k]-ung[0][k],v[1])
for name in ['speech','pilot','song','msp']:
    rand=score(name+'_random_frozen_io',name)
    out=score(name+'_source_frozen_output',name)
    src=score(name+'_source_frozen_io',name)
    for k in ['CE','acc','mCE']:
        compare(name+'_'+k,src[0][k]-rand[0][k],src[1])
# Independent roles for two disjoint subsets of the existing panel.
# Random A of size floor(n/2) selects a unique winner w. B supplies the
# normalized counts outside w. Integrate over all splits including ties via
# zero eligibility weight. Average the joint distribution of clip and split.
import itertools,math,functools
@functools.lru_cache(None)
def split_target(row):
    c=np.asarray(row)
    n=int(c.sum()); h=n//2
    weights=np.zeros((len(c),len(c)))
    for a in itertools.product(*(range(x+1) for x in row)):
        if sum(a)!=h or a.count(max(a))!=1:continue
        w=a.index(max(a)); b=c-a; b[w]=0
        if b.sum()==0:continue
        prob=math.prod(math.comb(x,y) for x,y in zip(row,a))/math.comb(n,h)
        weights[w]+=prob*b/b.sum()
    return weights
W=np.stack([split_target(tuple(y)) for y in Y])
eligible=W.sum((1,2))
def split_loss(p):
    logp=np.log(p)[:,None,:]-np.log1p(-p)[:,:,None]
    return -(logp*W).sum((1,2))
u,v=split_loss(P),split_loss(PS)
b=np.unique(A,return_inverse=True)[1]
idx=np.random.default_rng(20261213).integers(77,size=(10000,77))
boot=np.bincount(b,weights=u-v)[idx].sum(1)/np.bincount(b,weights=eligible)[idx].sum(1)
res['split_panel']={'prob':eligible.mean(),'contributing':int((eligible>0).sum()),
  'paired':u.sum()/eligible.sum(),'shuffled':v.sum()/eligible.sum(),
  'diff':(u-v).sum()/eligible.sum(),'ci':np.percentile(boot,[2.5,97.5]).tolist()}
# Target-training label frequency baselines and zero-shot source predictions
res['constant']={};res['zero']={}
for m in ['speech','pilot','song','msp']:
    freq=np.array([r['votes'] for r in man['pilot' if m=='song' else m] if r['split']=='train'])
    prior=(freq/freq.sum(1,keepdims=True)).mean(0)
    ids0,a0,c0,p0=load(m+'_source_frozen_io',m)
    unique=(c0==c0.max(1,keepdims=True)).sum(1)==1
    res['constant'][m]=dict(ce=float(-(np.log(prior.clip(1e-12))*c0/c0.sum(1,keepdims=True)).sum(1).mean()),
        correct=int(((c0.argmax(1)==prior.argmax()) & unique).sum()),unique=int(unique.sum()),
        onevote=int((np.diff(np.sort(c0),axis=1)[:,-1]==1).sum()),mean=prior.tolist())
    if m not in ('speech','song'):continue
    names=read('manifest_'+m)['classes']
    k=[names.index(x) for x in read('manifest_crema')['classes'] if x in names]
    projected=c0[:,k]
    keep=projected.sum(1)>0
    eligible=unique&np.isin(c0.argmax(1),k)
    c=projected[keep]
    mains=c.argmax(1)
    rows=np.arange(len(c))
    good=((c==c.max(1,keepdims=True)).sum(1)==1)&(c.sum(1)>c.max(1))
    q=c/c.sum(1,keepdims=True)
    res['zero'][m]=dict(original=int(eligible.sum()),projected=len(c),eligible=int(good.sum()),
                         fraction=1-c.sum()/c0.sum())
    for condition in ['real','shuffle','matched_prior']:
        with (D/(m+'_zero_'+condition+'.csv')).open(encoding='utf-8-sig') as fh:
            arr=sorted(csv.DictReader(fh),key=lambda r:r['clip_id'])
        assert [r['clip_id'] for r in arr]==np.array(ids0)[keep].tolist()
        assert np.array_equal(c,np.array([json.loads(x['vote_counts']) for x in arr]))
        p=np.array([json.loads(x['probabilities']) for x in arr])
        assert np.allclose(p.sum(1),1,atol=1e-5)
        p/=p.sum(1,keepdims=True)
        yy=q.copy();pp=p.copy()
        yy[rows,mains]=0; pp[rows,mains]=0
        pp/=pp.sum(1,keepdims=True)
        score_on_alt=-(yy*np.log(pp.clip(1e-15))).sum(1)/yy.sum(1).clip(1e-15)
        res['zero'][m][condition]=dict(ce=-(q*np.log(p)).sum(1).mean(),mCE=score_on_alt[good].mean(),
             correct=int(((mains==p.argmax(1))&eligible[keep]).sum()))
# Verify the empirical covariance identity for fixed predictions on each fold.
G=defaultdict(list)
for i,g in enumerate(Y):G[(fold[i],group(g))].append(i)
q=Y/Y.sum(1,keepdims=True)
z=np.log(P)
qc=np.empty_like(q);zc=np.empty_like(z)
for v in G.values():
    qc[v]=q[v].mean(0);zc[v]=z[v].mean(0)
assert np.isclose(((q-qc)*z).sum(),((q-qc)*(z-zc)).sum())
res['covariance_prediction_check']=float(((q-qc)*z).sum()/len(Y))
res['changed_share']=sum(sum(k['changed']) for k in res['exchange'])/(3*sum(k['train'] for k in res['exchange']))
assert np.array_equal(np.sort(Y.sum(1)),np.sort([sum(i['votes']) for i in s if i['split']!='test']))
res['crema_dev_votes']=int(Y.sum())

# Retrospective lower bound over temperature scaling. The SAME held-out
# labels fit and evaluate each inverse temperature. No new predictor is selected.
def bound(nll,kind):
    ok=np.isfinite(diff)
    # L = -log of model's conditional prediction, with a masked anchor.
    # Avoid renormalizing the trivially excluded class.
    Z=-nll[ok].copy(); tar=Q[ok].copy()
    w=Y[ok].argmax(1)
    mask=np.arange(Z.shape[1])[None,:]!=w[:,None]
    Z=Z[mask].reshape(-1,5);tar=tar[mask].reshape(-1,5)
    ix={'pooled':np.zeros(len(w),int),'fold_leader':6*fold[ok]+w}[kind]
    K=int(ix.max()+1)
    assert np.all(np.bincount(ix)>0)
    def calc(scale):
        a=Z*scale[ix,None];a-=a.max(1,keepdims=True)
        logp=a-np.log(np.exp(a).sum(1,keepdims=True))
        grad=np.bincount(ix,weights=((np.exp(logp)-tar)*Z).sum(1))
        loss=-(tar*logp).sum(1)
        return grad,loss
    lo=np.zeros(K);hi=np.ones(K)*10
    assert (calc(lo)[0]<0).all() and (calc(hi)[0]>0).all()
    for _ in range(55):
        mid=(lo+hi)/2;left=calc(mid)[0]<0
        lo=np.where(left,mid,lo);hi=np.where(left,hi,mid)
    grad,loss=calc(mid)
    assert abs(grad).max()<1e-8 and loss.mean()<=calc(np.ones(K))[1].mean()+1e-12
    return {'loss':float(loss.mean()),'temperature':(1/mid).tolist(),'min_cell':int(np.bincount(ix).min())}
res['sharpness']={name:{k:bound(nll,k) for k in ['pooled','fold_leader']} for name,nll in [('paired',L),('shuffled',LS)]}

res['discordant']={}
for metric in ['acc','pair']:
    better=R[metric]-S[metric]
    res['discordant'][metric]={
        'paired_only':int((better==1).sum()),'shuffled_only':int((better==-1).sum()),
        'both_correct':int(((R[metric]==1)&(S[metric]==1)).sum()),
        'both_incorrect':int(((R[metric]==0)&(S[metric]==0)).sum())}
(root/'summary.json').write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf8')
with (root/'metrics.csv').open('w',encoding='utf8',newline='') as fh:
    w=csv.writer(fh)
    w.writerow(['run','metric','mean','n','sum'])
    for model,metrics in res['tables'].items():
        for key,values in metrics.items():
            w.writerow([model,key,*values])
print('PASS: data alignment, counts, splits, 12 label permutations, probability sums, loss decomposition, ranking invariance.')
