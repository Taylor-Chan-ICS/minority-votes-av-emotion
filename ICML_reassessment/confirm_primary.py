"""Prospective extension only. Never use lightweight inputs as primary predictions."""
from train import (Path,np,torch,argparse,json,SEEDS,D,read,root,fit,standardizers,build,hashlib)
from evaluate import scores,paired,folds,dev
from marlin_transfer_20261210.study import STREAMS
from rater_variability_20261210.train_rater_model import pooled_features
arms=['paired','mean','perm101','perm202','perm303']
def summary(pred,y,a):
    T={}
    for method in ('soft','sampled'):
        for arm in arms:
            if (method,arm) in pred:
                T[method,arm]=scores(pred[method,arm],y)
        if all((method,arm) in T for arm in arms[2:]):
            T[method,'shuffle']={k:np.mean([T[method,arm][k] for arm in arms[2:]],axis=0) for k in T[method,'paired']}
    out={'metrics':{},'effects':{}}
    for (method,arm),v in T.items():
        out['metrics'][method+'_'+arm]={k:float(np.nanmean(x)) for k,x in v.items()}
    for k in T['soft','paired']:
        def gap(m):return T[m,'paired'][k]-T[m,'mean'][k]
        C={'soft_paired_minus_mean':gap('soft'),'sampled_paired_minus_mean':gap('sampled'),
             'interaction':gap('sampled')-gap('soft'),
             'sampled_minus_soft_paired':T['sampled','paired'][k]-T['soft','paired'][k]}
        for m in ('soft','sampled'):
            if (m,'shuffle') in T:C[m+'_paired_minus_shuffle']=T[m,'paired'][k]-T[m,'shuffle'][k]
        out['effects'][k]={key:paired(z,a) for key,z in C.items()}
    return out
def check_light():
    # Reuse only completed fits to test the analysis path. This mode writes no primary data.
    def readfit(t,arm):
        fs=[np.load(root/'fits'/f'{t}{j}.npz') for j in range(4)]
        return np.vstack([s['logit'][s['arms'].tolist().index(arm)].astype('d').mean(0) for s in fs])
    names=np.concatenate([np.load(root/'fits'/f'AV{j}.npz')['ids'] for j in range(4)])
    v={('soft',k):readfit('AV',k) for k in arms}
    v['sampled','paired']=readfit('SLS','paired')
    v['sampled','mean']=readfit('SM','mean')
    u=summary(v,np.array([dev[k]['votes'] for k in names]),np.array([dev[k]['group_id'] for k in names]))
    for k,z in u['effects'].items():
        for tag,code in [('soft_paired_minus_mean','AV_paired-mean'),('soft_paired_minus_shuffle','AV_paired-shuffle'),('sampled_paired_minus_mean','extra_paired-mean'),('sampled_minus_soft_paired','extra_paired-soft')]:
            assert abs(z[tag]['delta']-read(root/'results.json')['contrasts'][code][k]['delta'])<1e-10
        assert abs(z['interaction']['delta']-read(root/'alignment.json')['interaction'][k]['delta'])<1e-10
    print('PASS - analysis path on archived light results only')
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--check-light',action='store_true')
    parser.add_argument('--inspect',action='store_true')
    args=parser.parse_args()
    if args.check_light:return check_light()
    if args.cache is None:parser.error('Provide the original three-stream cache directory')
    rows=read(D/'manifest_crema.json')['samples']
    rows=[s for t in ('train','val') for s in rows if s['split']==t]
    ids=[s['clip_id'] for s in rows]
    assert len(ids)==6296 and set(ids)==set(dev)
    a=np.asarray([s['group_id'] for s in rows])
    y=np.asarray([s['votes'] for s in rows])
    missing=0
    for folder,key in STREAMS:
        n=sum((args.cache/folder/(i+'.npz')).is_file() for i in ids)
        missing+=len(ids)-n
        print(folder,n,'/',len(ids))
    if missing:raise SystemExit(f'Missing {missing} input files. No fits launched.')
    X=pooled_features(rows,args.cache)
    assert [v.shape[1] for v in X]==[3079,3332,3080] and all(torch.isfinite(v).all() for v in X)
    meta={'ordered_id_hash':hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
          'features':[hashlib.sha256(v.numpy().tobytes()).hexdigest() for v in X],
          'conditions':arms,'model_seeds':SEEDS,'torch':str(torch.__version__),'numpy':np.__version__,
          'protocol':'fixed epoch 9, four original folds. Primary contrast is soft paired minus mean conditional CE.'}
    if args.inspect:
        print(json.dumps(meta,indent=2));return
    if args.out is None:parser.error('Choose a new --out directory')
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'design.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    pred={(m,arm):np.full(y.shape,np.nan) for m in ('soft','sampled') for arm in arms}
    for i,F in enumerate(folds):
        held=np.isin(a,F)
        tr=np.flatnonzero(~held);te=np.flatnonzero(held)
        train=[v[tr] for v in X];val=[v[te] for v in X]
        targets,audit=build(y[tr],arms)
        stats=standardizers(train)
        for m,arm in pred:
            j=arms.index(arm)
            runs=[fit(seed,train,targets[j],stats,val,torch.Generator().manual_seed(9000+seed) if m=='sampled' else None) for seed in SEEDS]
            assert all(x[2]==311494 for x in runs)
            L=np.stack([x[0] for x in runs])
            pred[m,arm][te]=L.astype('d').mean(0)
            np.savez_compressed(args.out/f'{i}_{m}_{arm}.npz',ids=np.array(ids)[te],votes=y[te],logit=L,seeds=SEEDS,
                                losses=np.array([x[1] for x in runs]),audit=json.dumps(audit))
            print('complete',i,m,arm,flush=True)
    assert all(np.isfinite(t).all() for t in pred.values())
    out=summary(pred,y,a)
    (args.out/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')
    print('DONE',out['effects']['conditional'])
if __name__=='__main__':main()
