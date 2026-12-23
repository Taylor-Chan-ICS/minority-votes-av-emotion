"""Transductive actor-relative feature experiment. Run develop before test.

Actor identities index unlabeled groups only. No target actor vote labels are
used to compute centered features. The historical test remains exploratory.
"""
import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'av_emotion_accuracy_20261209'))
sys.path.insert(0, str(ROOT))
import mobilevit_actor_cv as teacher
from temporal_alignment_20261210.data import load_predictions, read_manifest, save_predictions, votes
from temporal_alignment_20261210.evaluate import paired_stats, score

BASE_CONFIG = dict(audio="both",shape=False,hard=0.4,video="concat",visual_dimension=3079)
# Use the same reference encoders and training targets for each context ablation.
MODES = ("raw", "visual_center", "av_center", "av_relative")
EPOCHS = 16
SEEDS = (13,37,71)
teacher.C = ROOT/'cache/crema_beit_emotion_large'
torch.set_num_threads(2)


def load(split):
    rows, features = teacher.load(split)
    vb = teacher.features(rows)
    features = teacher.transform(features, vb, "concat")
    return rows, features


def slice_features(x, ix):
    return [t[ix] for t in x]


def context_features(x, rows, reference, mode):
    if mode == "raw":
        return x
    applicable = (2, 3) if mode == "visual_center" else (0, 1, 2, 3, 4, 5)
    output = list(x)
    groups = sorted({str(row['group_id']) for row in rows})
    for stream in applicable:
        values = x[stream]
        pooled = values.mean(1)
        center = reference[stream]
        changed = values.clone()
        for actor in groups:
            idx = torch.tensor([i for i, row in enumerate(rows) if str(row['group_id']) == actor],
                               device=values.device)
            if len(idx) < 3:
                continue
            actor_means = pooled[idx]
            leave_one = (actor_means.sum(0,keepdim=True)-actor_means)/(len(idx)-1)
            delta = leave_one-center
            if mode == "av_relative":
                changed[idx] = values[idx] - delta[:,None,:]
            else:
                changed[idx] = values[idx] - 0.5*delta[:,None,:]
        output[stream] = changed
    return output


def reference(x):
    return [t.mean((0,1)) for t in x[:-1]]


@torch.inference_mode()
def predict(model, x):
    model.eval()
    result=[]
    for start in range(0, len(x[-1]), 128):
        result.append(model(slice_features(x,slice(start,start+128))).float().softmax(1).cpu())
    return torch.cat(result).numpy()


def fit(c, training, evaluation, seed, epochs, out):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model=teacher.Model(c).cuda()
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    optimizer=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=.05)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,35,eta_min=2.5e-5)
    y=training[-1]
    q=y/y.sum(1,keepdim=True)
    unique=(y==y.max(1,keepdim=True).values).sum(1)==1
    target=torch.where(unique[:,None],.6*q+.4*F.one_hot(y.argmax(1),6),q)
    best=None
    steps=0
    history=[]
    for epoch in range(1,epochs+1):
        model.train()
        for ids in torch.randperm(len(y),device='cuda').split(64):
            optimizer.zero_grad(set_to_none=True)
            logits=model(slice_features(training,ids))
            loss=-(target[ids]*logits.float().log_softmax(-1)).sum(-1).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1)
            optimizer.step()
            steps+=1
            with torch.no_grad():
                decay=min(.99,(1+steps)/(10+steps))
                for p,e in zip(model.parameters(),ema.parameters()):
                    e.lerp_(p,1-decay)
        scheduler.step()
        if evaluation is not None:
            p=predict(ema,evaluation)
            met=score(p,evaluation[-1].cpu().numpy())
            rec=dict(epoch=epoch,**met)
            history.append(rec)
            if best is None or (rec['correct'],-rec['ce'])>(best[0]['correct'],-best[0]['ce']):
                best=(rec,p)
        if evaluation is None or epoch%4==0:
            print(out.name,epoch,'/',epochs, (best[0]['accuracy'] if best else ''),flush=True)
    return (best,history) if evaluation is not None else ema


def dev(out, pairs,max_epochs):
    train_rows,x=load('train')
    val_rows,y=load('val')
    manifest = read_manifest(ROOT/'manifests/crema_d.json')
    # Source row order is checked by explicit keys; archived predictions are aligned to actual rows.
    val_counts=y[-1].cpu().numpy()
    base = load_predictions(ROOT/'runs/accuracy_relay_20261210_beit_suffix/val_00.csv',val_rows)
    context=reference(x)
    records=[dict(mode='base',weight=0.,metrics=score(base,val_counts))]
    for mode in MODES:
        xt=context_features(x,train_rows,context,mode)
        yt=context_features(y,val_rows,context,mode)
        (best,p),history=fit(BASE_CONFIG,xt,yt,37,max_epochs,out/mode)
        d=out/mode; d.mkdir(exist_ok=True)
        write_json(d/'history.json',history)
        save_predictions(d/'validation.csv',val_rows,p)
        for weight in (0.15,0.30,0.50,1.0):
            candidate=(1-weight)*base+weight*p
            record=dict(mode=mode,epochs=best['epoch'],weight=weight,metrics=score(candidate,val_counts),
                        paired=paired_stats(base,candidate,val_counts,[r['group_id'] for r in val_rows])['all'])
            records.append(record)
            print('VALIDATION',record,flush=True)
        del xt,yt
        torch.cuda.empty_cache()
    winner=max(records,key=lambda q:(q['metrics']['correct'],-q['metrics']['ce']))
    result=dict(winner=winner,all=records,protocol=pairs,code_sha256=digest(Path(__file__)))
    write_json(out/'locked.json',result)
    print('LOCKED',winner,flush=True)


def test(out):
    lock=read_json(out/'locked.json')
    protocol=dict(manifest=digest(ROOT/'manifests/crema_d.json'), code=digest(Path(__file__)),
                  reference_val=digest(ROOT/'runs/accuracy_relay_20261210_beit_suffix/val_00.csv'),
                  reference_test=digest(ROOT/'runs/accuracy_relay_20261210_beit_suffix_refit77/test_locked.csv'))
    if lock['protocol']!=protocol or lock['code_sha256']!=digest(Path(__file__)):
        raise ValueError('Locked inputs have changed.')
    selected=lock['winner']
    if selected['mode']=='base':
        print('No net validation improvement; reference remains the locked winner.',flush=True)
        write_json(out/'test_skipped.json',dict(reason='validation selected reference',selection=selected))
        return
    train_rows,x=load('train')
    val_rows,v=load('val')
    combined=[torch.cat((a,b),dim=0) for a,b in zip(x,v)]
    del x,v
    test_rows,t=load('test')
    raw_center=reference(combined)
    x=context_features(combined,train_rows+val_rows,raw_center,selected['mode'])
    t=context_features(t,test_rows,raw_center,selected['mode'])
    del combined
    torch.cuda.empty_cache()
    outputs=[]
    for seed in SEEDS:
        model=fit(BASE_CONFIG,x,None,seed,selected['epochs'],out/f'seed_{seed}')
        p=predict(model,t)
        save_predictions(out/f'branch_seed_{seed}.csv',test_rows,p)
        torch.save(model.state_dict(),out/f'model_{seed}.pt')
        outputs.append(p)
        del model
        torch.cuda.empty_cache()
    branch=np.mean(outputs,axis=0)
    base=load_predictions(ROOT/'runs/accuracy_relay_20261210_beit_suffix_refit77/test_locked.csv',test_rows)
    p=(1-selected['weight'])*base+selected['weight']*branch
    counts=t[-1].cpu().numpy()
    save_predictions(out/'test_selected.csv',test_rows,p)
    record=dict(selection=selected,base=score(base,counts),branch=score(branch,counts),
                test=score(p,counts),paired=paired_stats(base,p,counts,[r['group_id'] for r in test_rows]),
                protocol='Transductive actor context, known actor grouping, no target labels in context; historical test.')
    write_json(out/'test_results.json',record)
    print('TEST',record['test'],flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('phase',choices=['develop','test'])
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--epochs',type=int,default=EPOCHS)
    a=ap.parse_args()
    if a.epochs<=0: ap.error('epochs must be positive')
    out=a.out.resolve()
    if a.phase=='develop':
        out.mkdir(parents=True,exist_ok=True)
        if (out/'locked.json').exists(): raise FileExistsError(out/'locked.json')
        refs=dict(manifest=digest(ROOT/'manifests/crema_d.json'), code=digest(Path(__file__)),
                  reference_val=digest(ROOT/'runs/accuracy_relay_20261210_beit_suffix/val_00.csv'),
                  reference_test=digest(ROOT/'runs/accuracy_relay_20261210_beit_suffix_refit77/test_locked.csv'))
        # Dev records the hash of the pre-existing heldout prediction without loading its scores.
        dev(out,refs,a.epochs)
    else:
        test(out)


if __name__=='__main__':
    main()

