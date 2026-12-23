"""Cross-fitted external categorical speech representations and AV vote supervision."""
import copy,itertools,json,csv,time
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
from new_feature_training import R,load as oldload,score,save_preds,dump
from legacy_model import FusionNet
O=R/'runs/accuracy_relay_20261209_external_audio_cv'
torch.set_num_threads(2)

def load(split):
 rows,x=oldload(split);a=[x[3],x[0][:,:,3072:].contiguous(),x[2],x[1][:,:,3333:].contiguous()];y=x[-1];del x
 for cache,key in [('crema_hubert_superb','audio_seq'),('crema_odyssey_categorical','audio_seq'),('crema_face_blendshapes','visual_seq')]:
  out=[]
  for r in rows:
   with np.load(R/'cache'/cache/(r['clip_id']+'.npz')) as z:out.append(z[key])
  a.append(torch.tensor(np.stack(out),dtype=torch.float32,device='cuda'))
 return rows,a+[y]

def sliced(x,ids):return [z[ids] for z in x]

class Model(nn.Module):
 def __init__(self,c):
  super().__init__();self.c=c;self.norms=nn.ModuleList([nn.LayerNorm(d) for d in [2048,1024,1416,1024]]);self.hn=nn.LayerNorm(1024);self.hp=nn.LayerNorm(256);self.on=nn.LayerNorm(1024)
  ad=3072+dict(hubert=3332,odyssey=3080,both=6412)[c['audio']];vd=2440+(159 if c['shape'] else 0);self.net=FusionNet(ad,vd,6,192,architecture='cross_global',dropout=.5)
 def forward(self,x):
  a1,a2,v1,v2=[norm(z) for norm,z in zip(self.norms,x[:4])];a=[a1,a2];v=[v1,v2]
  if self.c['audio'] in ['hubert','both']:
   h=x[4];a.append(torch.cat([self.hn(h[:,:,:3072].reshape(*h.shape[:2],3,1024)).flatten(-2),self.hp(h[:,:,3072:3328]),h[:,:,3328:]-h[:,:,3328:].mean(-1,keepdim=True)],-1))
  if self.c['audio'] in ['odyssey','both']:
   h=x[5];a.append(torch.cat([self.on(h[:,:,:3072].reshape(*h.shape[:2],3,1024)).flatten(-2),h[:,:,3072:]-h[:,:,3072:].mean(-1,keepdim=True)],-1))
  if self.c['shape']:
   shape=x[6];v.append(torch.cat([shape,shape-shape.mean(1,keepdim=True),F.pad(shape[:,1:]-shape[:,:-1],(0,0,1,0))],-1)*4)
  return self.net(torch.cat(a,-1),torch.cat(v,-1))

def predict(m,x):
 m.eval()
 with torch.inference_mode():return torch.cat([m(sliced(x,slice(i,i+128))).softmax(1) for i in range(0,len(x[-1]),128)])

def fit(c,x,v,seed,epochs,select):
 torch.manual_seed(seed);np.random.seed(seed);m=Model(c).cuda();ema=copy.deepcopy(m).eval().requires_grad_(False);y=x[-1];q=y/y.sum(1,keepdim=True);u=(y==y.max(1,keepdim=True).values).sum(1)==1;h=F.one_hot(y.argmax(1),6).float();target=torch.where(u[:,None],(1-c['hard'])*q+c['hard']*h,q)
 opt=torch.optim.AdamW(m.parameters(),lr=5e-4,weight_decay=.05);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,35,eta_min=2.5e-5);best=(-1,float('inf'));step=0;hist=[]
 for ep in range(1,epochs+1):
  m.train();order=torch.randperm(len(y),device='cuda')
  for off in range(0,len(y),64):
   ids=order[off:off+64];z=m(sliced(x,ids));loss=-(target[ids]*z.log_softmax(1)).sum(1).mean();opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();step+=1
   with torch.no_grad():
    decay=min(.99,(1+step)/(10+step))
    for p,e in zip(m.parameters(),ema.parameters()):e.lerp_(p,1-decay)
  sch.step()
  if select:
   p=predict(ema,v);met=score(p,v[-1]);hist.append(dict(epoch=ep,**met))
   if (met['accuracy'],-met['ce'])>(best[0],-best[1]):best=(met['accuracy'],met['ce']);bm=met;be=ep;bp=p.detach().clone()
 return (bm,be,bp,hist) if select else ema

def main():
 O.mkdir(exist_ok=True);rows,x=load('train');folds=json.load(open(R/'runs/accuracy_relay_20261209_actor_cv/protocol.json'))['fold_actors'];configs=[dict(audio=a,shape=s,hard=h) for a in ['hubert','odyssey','both'] for s in [False,True] for h in [0.,.4]]
 dump(O/'protocol.json',dict(configs=configs,fold_actors=folds,epochs=35,cv_seed=37,final_seeds=[13,37,71],selection='OOF unique-top accuracy, tieCE; candidate prediction for each training actor from model excluding that actor; equal combinations of1..3 candidates only; no originaltest or fixedvalidation used for choice',final='refit selected candidate recipes with medianCVepoch on77train+validationactors; cosine horizon stays35, stop at selectedmedian; EMA as CV; equal candidate andseed average',external_labels='upstream IEMOCAP and MSP-Podcast; CREMA only original train labels in CV',target='original audiovisual crowdvotes',secondary='predeclared equal mean with previous rich_cv locked ensemble; no test weight search'))
 records=json.load(open(O/'results.json')) if (O/'results.json').exists() else [];preds=[]
 for record in records:
  old={r['clip_id']:json.loads(r['probabilities']) for r in csv.DictReader(open(O/f"oof_{record['id']:02d}.csv"))};preds.append(torch.tensor([old[r['clip_id']] for r in rows],device='cuda'))
 for ci,c in enumerate(configs):
  if any(record['id']==ci for record in records):continue
  oof=torch.zeros_like(x[-1]);fs=[]
  for fi,actors in enumerate(folds):
   mask=torch.tensor([r['group_id'] in actors for r in rows],device='cuda');met,ep,p,hist=fit(c,sliced(x,~mask),sliced(x,mask),37,35,True);oof[mask]=p;fs.append(dict(fold=fi,epoch=ep,validation=met));dump(O/f'history_{ci:02d}_{fi}.json',hist);print('EXTERNAL_CV_FOLD',ci,fi,ep,met,flush=True);torch.cuda.empty_cache()
  met=score(oof,x[-1]);rec=dict(id=ci,config=c,folds=fs,oof=met,epochs=int(np.median([r['epoch'] for r in fs])));records.append(rec);preds.append(oof);save_preds(O/f'oof_{ci:02d}.csv',rows,oof,x[-1]);dump(O/'results.json',records);print('EXTERNAL_CV_CONFIG',rec,flush=True)
 combinations=[]
 for n in [1,2,3]:
  for ids in itertools.combinations(range(len(preds)),n):
   p=torch.stack([preds[i] for i in ids]).mean(0);met=score(p,x[-1]);combinations.append(dict(ids=list(ids),oof=met))
 chosen=max(combinations,key=lambda r:(r['oof']['accuracy'],-r['oof']['ce']));chosen['recipes']=[records[i] for i in chosen['ids']];dump(O/'ensemble_candidates.json',combinations);dump(O/'locked_selection.json',chosen);print('EXTERNAL_CV_LOCKED',chosen,flush=True)
 del preds,oof,p;vr,v=load('val');x=[torch.cat([a,b]) for a,b in zip(x,v)];del v;torch.cuda.empty_cache()
 for record in chosen['recipes']:
  for seed in [13,37,71]:
   m=fit(record['config'],x,None,seed,record['epochs'],False);torch.save(dict(model=m.state_dict(),config=record['config'],epoch=record['epochs'],seed=seed),O/f"model_{record['id']:02d}_s{seed}.pt");del m;torch.cuda.empty_cache()
 del x;torch.cuda.empty_cache();rows,x=load('test');out=[]
 for record in chosen['recipes']:
  for seed in [13,37,71]:
   state=torch.load(O/f"model_{record['id']:02d}_s{seed}.pt",weights_only=True,map_location='cpu');m=Model(state['config']).cuda();m.load_state_dict(state['model']);out.append(predict(m,x));del m
 p=torch.stack(out).mean(0);met=score(p,x[-1]);save_preds(O/'test_locked.csv',rows,p,x[-1]);dump(O/'test_locked_metrics.json',dict(selection=chosen,test=met));print('EXTERNAL_AUDIO_CV_TEST',met,flush=True)
 old={r['clip_id']:json.loads(r['probabilities']) for r in csv.DictReader(open(R/'runs/accuracy_relay_20261209_rich_cv/test_locked.csv'))};old=torch.tensor([old[r['clip_id']] for r in rows],device='cuda');p=(p+old)/2;met=score(p,x[-1]);save_preds(O/'test_fixed_blend.csv',rows,p,x[-1]);dump(O/'test_fixed_blend_metrics.json',met);print('EXTERNAL_AUDIO_CV_FIXED_BLEND',met,flush=True)
if __name__=='__main__':main()
