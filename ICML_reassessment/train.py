"""Local robustness study. Run after extract.py and panels.py."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import sys,time,json,hashlib,math,argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'analysis/training'))
from rater_variability_20261210.train_rater_model import ClipResidual
from marlin_transfer_20261210.study import standardizers
from av_emotion.model import vote_targets
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
D=root.parent/'analysis/inputs'
SEEDS=[13,37,71]
FULL=['paired','mean','half','prior','perm101','perm202','perm303']
def read(p):return json.loads(p.read_text(encoding='utf8'))
def build(c,arms):
    q=c/c.sum(1,keepdims=True)
    g=defaultdict(list)
    for j,y in enumerate(c):
        g[tuple(np.flatnonzero(y==y.max())),tuple(sorted(y))].append(j)
    mean=q.copy()
    for js in g.values():mean[js]=q[js].mean(0)
    targets={'paired':q,'mean':mean,'half':(mean+q)/2}
    assert np.allclose(mean.sum(0),q.sum(0))
    x={'groups':len(g),'n':len(c),'changed_mean':int(np.any(abs(q-mean)>1e-8,axis=1).sum())}
    for arm in arms:
        if arm in targets:continue
        if arm=='global':
            targets[arm]=q[np.random.default_rng(101).permutation(len(q))];continue
        kind,seed=('matched_prior',13) if arm=='prior' else ('shuffle',int(arm[4:]))
        target,_,_,audit=vote_targets(c,kind,epsilon=.1,shrinkage=2.,fixed_weight=.5,swap_seed=seed)
        if kind=='shuffle':
            assert audit['changed_top_classes']==0
            assert np.allclose(np.sort(q),np.sort(target))
            for js in g.values():assert np.allclose(q[js].sum(0),target[js].astype('d').sum(0),atol=1e-5)
            x[arm]=audit['changed_targets']
        targets[arm]=target
    ts=[torch.as_tensor(targets[k],dtype=torch.float32) for k in arms]
    assert all(torch.allclose(t.sum(1),torch.ones(len(c))) for t in ts)
    return ts,x
def fit(seed,X,T,stats,H,sampler=None):
    torch.manual_seed(seed);rng=torch.Generator().manual_seed(seed)
    model=ClipResidual('soft_av',[x.shape[1] for x in X],torch.ones(1))
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.02)
    n=len(T)
    base=torch.full((n,6),1/6)
    model.train()
    losses=[]
    for epoch in range(9):
        total=0.
        if sampler is not None:
            vals=torch.rand(n,generator=sampler)
            draw=(vals[:,None]>=T.cumsum(1)).sum(1).clamp_max(5)
            epoch_target=torch.nn.functional.one_hot(draw,6).float()
        else:epoch_target=T
        for ix in torch.randperm(n,generator=rng).split(128):
            log,delta=model(base[ix],tuple(v[ix] for v in X),stats)
            loss=-(epoch_target[ix]*(log+delta).log_softmax(1)).sum(1).mean()+.0125*delta.square().mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total+=float(loss.detach())*len(ix)
        losses.append(total/n)
    model.eval()
    with torch.no_grad():
        _,L=model(torch.full((len(H[0]),6),1/6),H,stats)
    return L.numpy(),losses,sum(p.numel() for p in model.parameters())
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,default=root/'cache')
    parser.add_argument('--out',type=Path,default=root/'fits')
    parser.add_argument('--fold',type=int,nargs='+',default=range(4))
    parser.add_argument('--mode',nargs='+',default=['AV','AB','BA','V','A'])
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    t=time.time()
    samples=read(D/'manifest_crema.json')['samples']
    dev={i['clip_id']:i for i in samples if i['split']!='test'}
    ids=sorted(dev)
    panel=read(root/'panels.json')['counts']
    F=read(D/'cv_config.json')['folds']
    assert len(ids)==6296 and set(ids)==set(panel)
    X=[]
    for i in range(0,len(ids),128):
        subset=ids[i:i+128]
        with np.load(args.cache/('x%04d_%04d.npz'%(i,len(subset)))) as d:
            assert np.array_equal(d['ids'],subset)
            X.append((d['video'],d['audio']))
    features=[torch.from_numpy(np.vstack(v)).float() for v in zip(*X)]
    for f in args.fold:
        actors=set(F[f])
        train=np.array([i for i,k in enumerate(ids) if dev[k]['group_id'] not in actors])
        hold=np.array([i for i,k in enumerate(ids) if dev[k]['group_id'] in actors])
        Y=np.array([dev[k]['votes'] for k in ids])
        split=np.array([panel[k] for k in ids])
        assert np.array_equal(split.sum(1),Y)
        for mode in args.mode:
            filename=args.out/(mode+str(f)+'.npz')
            if filename.exists():continue
            arm=['mean'] if mode=='SM' else ['paired','perm101','global'] if mode=='SLS' else FULL if mode=='AV' else ['paired','mean','perm101'] if mode in ('AB','BA') else ['paired','mean']
            train_y,eval_y=(split[:,0],split[:,1]) if mode=='AB' else (split[:,1],split[:,0]) if mode=='BA' else (Y,Y)
            tr=train[train_y[train].sum(1)>0]
            te=hold[eval_y[hold].sum(1)>0]
            matrices=features[:1] if mode=='V' else features[1:] if mode=='A' else features
            X=[v[tr] for v in matrices];H=[v[te] for v in matrices]
            stats=standardizers(X)
            targets,audit=build(train_y[tr],arm)
            L=np.empty((len(arm),len(SEEDS),len(te),6),'f')
            history={}
            for k,ar in enumerate(arm):
                history[ar]=[]
                for s,seed in enumerate(SEEDS):
                    L[k,s],loss,npar=fit(seed,X,targets[k],stats,H,torch.Generator().manual_seed(9000+seed) if mode in ('SLS','SM') else None)
                    history[ar].append(loss)
                print(f,mode,ar,round(time.time()-t,1),'s',flush=True)
            assert np.isfinite(L).all()
            tmp=filename.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,logit=L,ids=np.array(ids)[te],votes=eval_y[te],arms=arm,seeds=SEEDS,
                npar=npar,history=json.dumps(history),stats=json.dumps(audit),torch_version=str(torch.__version__))
            tmp.replace(filename)
    print('DONE',time.time()-t)
if __name__=='__main__':main()
