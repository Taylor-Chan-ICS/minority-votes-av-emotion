"""New lightweight facial multitask representation with matched actor-CV controls."""
import copy,csv,itertools,json,subprocess,sys,time
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from external_audio_actor_cv import R,load,Model as Base,predict,sliced
from new_feature_training import score,save_preds,dump
O=R/'runs/accuracy_relay_20261210_mobilevit_cv'
C=R/'cache/crema_mobilevit_mtl';A=R/'runs/accuracy_relay_20261210_aligned_common_cv'
EXTRACTOR='extract_mobilevit_mtl.py'
FEATURE_ROLE='frozen facial features'
HEAD_EPOCHS=35
RECIPES=None
VIEWS=['mobile','concat']
CONFIGS_OVERRIDE=None
CONTROL_FILTER=None
LOCK_HELD=False
TRAINING_LOCK=R/'cache/relay_training_gpu.lock'
EPOCH_FILTER=None
TRAINING_DESCRIPTION='AdamW,35epoch cosine, mini-batch EMA'
torch.set_num_threads(2)

class Model(Base):
    def __init__(self,c):
        super().__init__(c)
        if c['video']=='native':return
        mobile=c.get('visual_dimension') or json.load(open(C/'report_train_val.json'))['dimensions']
        width=mobile+(1416 if c['video']=='concat' else 0)
        # A 1416dim temporal-pooling ablation changes only the inputs, so preserve
        # the exact original projection initialization as a matched control.
        if width==1416:return
        self.norms[2]=nn.LayerNorm(width)
        self.net.visual[0]=nn.Linear(width+1024+(159 if c['shape'] else 0),192)

def features(rows):
    values=[]
    for row in rows:
        with np.load(C/(row['clip_id']+'.npz')) as z:values.append(z['visual_seq'])
    return torch.tensor(np.stack(values),device='cuda',dtype=torch.float32)

def transform(x,video,mode):
    out=list(x)
    if mode=='mobile':out[2]=video
    elif mode=='concat':out[2]=torch.cat([x[2],video],-1)
    elif mode!='native':raise ValueError(mode)
    return out

def fit(c,x,v,seed,epochs,select):
    torch.manual_seed(seed);np.random.seed(seed);m=Model(c).cuda();ema=copy.deepcopy(m).eval().requires_grad_(False)
    y=x[-1];q=y/y.sum(1,keepdim=True);unique=(y==y.max(1,keepdim=True).values).sum(1)==1
    target=torch.where(unique[:,None],(1-c['hard'])*q+c['hard']*F.one_hot(y.argmax(1),6),q)
    optimizer=torch.optim.AdamW(m.parameters(),lr=5e-4,weight_decay=.05)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,HEAD_EPOCHS,eta_min=2.5e-5)
    predictions=[];history=[];step=0
    for epoch in range(1,epochs+1):
        m.train();order=torch.randperm(len(y),device='cuda')
        for off in range(0,len(y),64):
            ids=order[off:off+64];logits=m(sliced(x,ids));loss=-(target[ids]*logits.log_softmax(1)).sum(1).mean()
            optimizer.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);optimizer.step();step+=1
            with torch.no_grad():
                decay=min(.99,(1+step)/(10+step))
                for p,e in zip(m.parameters(),ema.parameters()):e.lerp_(p,1-decay)
        scheduler.step()
        if select:
            p=predict(ema,v);predictions.append(p.cpu());history.append(dict(epoch=epoch,**score(p,v[-1])))
    return (torch.stack(predictions),history) if select else ema

def main():
    global LOCK_HELD
    if (O/'test_locked_metrics.json').exists():
        print('VISUAL_REPRESENTATION_ALREADY_COMPLETED',str(O),flush=True);return
    if not (C/'report_train_val.json').exists() or not (A/'test_locked_metrics.json').exists() or not (R/'runs/accuracy_relay_20261210_dual_head_cv/test_locked_metrics.json').exists():raise FileNotFoundError('This historical pilot requires its archived feature and baseline runs.')
    if not LOCK_HELD:
        import fcntl
        with TRAINING_LOCK.open('a') as lock:
            print('WAITING_SHARED_TRAINING_SLOT',str(O),flush=True);fcntl.flock(lock,fcntl.LOCK_EX);LOCK_HELD=True
            return main()
    O.mkdir(exist_ok=True);rows,x=load('train');video=features(rows)
    folds=json.load(open(A/'protocol.json'))['fold_actors']
    recipes=RECIPES if RECIPES is not None else [dict(audio='hubert',shape=True,hard=.4),dict(audio='odyssey',shape=True,hard=0.),dict(audio='both',shape=False,hard=.4)]
    configs=[dict(**r,video=view,visual_dimension=json.load(open(C/'report_train_val.json'))['dimensions']) for r in recipes for view in VIEWS]
    if CONFIGS_OVERRIDE is not None:configs=CONFIGS_OVERRIDE
    dump(O/'protocol.json',dict(configs=configs,fold_actors=folds,
        source=json.load(open(C/'report_train_val.json'))['source'],
        training=TRAINING_DESCRIPTION,
        architecture=f'same192widthcrossattention fusion, replace nativeface stream or concatenate {FEATURE_ROLE}; other cached audio features unchanged',
        control='reuse three native-only COMMON-EPOCH actor-CV records from aligned_common_cv; identical recipe, folds, seed, scheduler and EMA',
        selection='common epoch aggregated over all three training actor folds; equal combinations 1..3 candidates; original test excluded',
        final='77 non-test actors, fixed seeds13/37/71 and35epoch scheduler horizon; historical original test remains exploratory'))
    if (O/'results.json').exists():records=json.load(open(O/'results.json'))
    else:
        records=[]
        for record in json.load(open(A/'results.json')):
            if record['config']['view']!='native' or (CONTROL_FILTER is not None and not CONTROL_FILTER(record)):continue
            c=record['config'].copy();c.pop('view');c['video']='native';ci=len(records)
            records.append(dict(id=ci,config=c,epochs=record['epochs'],oof=record['oof'],control_source=record['id']))
            (O/f'oof_{ci:02d}.csv').write_bytes((A/f"oof_{record['id']:02d}.csv").read_bytes())
        dump(O/'results.json',records)
    preds=[]
    for record in records:
        table={r['clip_id']:json.loads(r['probabilities']) for r in csv.DictReader(open(O/f"oof_{record['id']:02d}.csv"))}
        preds.append(torch.tensor([table[r['clip_id']] for r in rows],device='cuda'))
    epochs=None;p=None;xx=None
    for offset,c in enumerate(configs,len([r for r in records if 'control_source' in r])):
        if any(r['id']==offset for r in records):continue
        xx=transform(x,video,c['video']);epochs=torch.zeros(35,len(rows),6)
        for fi,actors in enumerate(folds):
            mask=torch.tensor([r['group_id'] in actors for r in rows],device='cuda');path=O/f'fold_{offset:02d}_{fi}.pt'
            if path.exists():p=torch.load(path,weights_only=True)
            else:
                p,h=fit(c,sliced(xx,~mask),sliced(xx,mask),37,35,True);torch.save(p,path);dump(O/f'history_{offset:02d}_{fi}.json',h)
            epochs[:,mask.cpu()]=p;print('MOBILEVIT_CV_FOLD',offset,fi,flush=True);torch.cuda.empty_cache()
        history=[dict(epoch=i+1,**score(p.cuda(),x[-1])) for i,p in enumerate(epochs)]
        if EPOCH_FILTER is not None:history=[r for r in history if EPOCH_FILTER(c,r['epoch'])]
        best=max(history,key=lambda r:(r['accuracy'],-r['ce']));p=epochs[best['epoch']-1].cuda()
        record=dict(id=offset,config=c,epochs=best['epoch'],oof=best);records.append(record);preds.append(p)
        save_preds(O/f'oof_{offset:02d}.csv',rows,p,x[-1]);dump(O/f'common_history_{offset:02d}.json',history);dump(O/'results.json',records);print('MOBILEVIT_CV_CONFIG',record,flush=True)
    choices=[]
    for n in [1,2,3]:
        for ids in itertools.combinations(range(len(records)),n):choices.append(dict(ids=list(ids),oof=score(torch.stack([preds[i] for i in ids]).mean(0),x[-1])))
    chosen=max(choices,key=lambda r:(r['oof']['accuracy'],-r['oof']['ce']));chosen['recipes']=[records[i] for i in chosen['ids']]
    dump(O/'locked_selection.json',chosen);dump(O/'ensemble_candidates.json',choices);print('MOBILEVIT_CV_LOCKED',chosen,flush=True)
    del preds,epochs,p,xx;vr,v=load('val');video=torch.cat([video,features(vr)]);x=[torch.cat([z,w]) for z,w in zip(x,v)];del v;torch.cuda.empty_cache()
    for record in chosen['recipes']:
        xx=transform(x,video,record['config']['video'])
        for seed in [13,37,71]:
            path=O/f"model_{record['id']:02d}_s{seed}.pt"
            if path.exists():continue
            if record['config']['video']=='native' and 'control_source' in record:
                previous=A/f"model_{record['control_source']:02d}_s{seed}.pt"
                if previous.exists():
                    state=torch.load(previous,weights_only=True,map_location='cpu');old=state['config'].copy();old.pop('view',None);old['video']='native'
                    assert old==record['config'] and state['epoch']==record['epochs'] and state['seed']==seed
                    torch.save({**state,'config':record['config']},path);continue
            m=fit(record['config'],xx,None,seed,record['epochs'],False);torch.save(dict(model=m.state_dict(),config=record['config'],epoch=record['epochs'],seed=seed),path);del m;torch.cuda.empty_cache()
    del x,xx,video;torch.cuda.empty_cache()
    subprocess.run([sys.executable,str(Path(__file__).with_name(EXTRACTOR)),'--gpu','test'],check=True)
    rows,x=load('test');video=features(rows);outputs=[]
    for record in chosen['recipes']:
        xx=transform(x,video,record['config']['video'])
        for seed in [13,37,71]:
            state=torch.load(O/f"model_{record['id']:02d}_s{seed}.pt",weights_only=True,map_location='cpu');m=Model(state['config']).cuda();m.load_state_dict(state['model']);outputs.append(predict(m,xx));del m
    p=torch.stack(outputs).mean(0);met=score(p,x[-1]);save_preds(O/'test_locked.csv',rows,p,x[-1]);dump(O/'test_locked_metrics.json',dict(selection=chosen,test=met));print('MOBILEVIT_CV_TEST',met,flush=True)

if __name__=='__main__':main()
