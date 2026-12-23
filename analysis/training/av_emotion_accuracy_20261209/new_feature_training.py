"""Accuracy relay with native-face and external emotion audio features.
Train/validation only during sweep; one locked candidate assessed on historical test later.
"""
import argparse,csv,json,hashlib,math,time,os,copy
from pathlib import Path
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
from legacy_model import FusionNet
R=Path(__file__).resolve().parents[1];BASE=R/'cache/crema_hse_b2_hicmae_cached'
NATIVE=R/'cache/crema_native_b2_features';AUDIO=R/'cache/crema_audeering'
OUT=R/'runs/accuracy_relay_20261209_v3'
torch.set_num_threads(2)
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False))
def score(p,y):
 q=y/y.sum(1,keepdim=True);u=(y==y.max(1,keepdim=True).values).sum(1)==1;t=y.argmax(1);pred=p.argmax(1)
 hit=torch.bincount(t[u&(pred==t)],minlength=6).float();sup=torch.bincount(t[u],minlength=6).float();ps=torch.bincount(pred[u],minlength=6).float()
 return {'accuracy':float((pred[u]==t[u]).float().mean()),'correct':int((pred[u]==t[u]).sum()),'n':int(u.sum()),'macro_f1':float((2*hit/(sup+ps).clamp_min(1))[sup>0].mean()),'ce':float(-(q*p.clamp_min(1e-10).log()).sum(1).mean()),'brier':float(((p-q)**2).sum(1).mean())}
def load(split):
 rows=[r for r in json.load(open(R/'manifests/crema_d.json'))['samples'] if r['split']==split]
 arrays=[[],[],[],[],[]]
 for r in rows:
  with np.load(BASE/(r['clip_id']+'.npz')) as x:arrays[0].append(x['audio_seq']);arrays[1].append(x['visual_seq'])
  with np.load(NATIVE/(r['clip_id']+'.npz')) as x:arrays[2].append(x['visual_seq'])
  with np.load(AUDIO/(r['clip_id']+'.npz')) as x:arrays[3].append(x['audio_seq'])
  arrays[4].append(r['votes'])
 return rows,[torch.tensor(np.stack(x),dtype=torch.float32,device='cuda') for x in arrays]
def save_preds(path,rows,p,y):
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['clip_id','speaker_id','vote_counts','probabilities']);w.writeheader()
  for r,prob,v in zip(rows,p.cpu().tolist(),y.cpu().tolist()):w.writerow({'clip_id':r['clip_id'],'speaker_id':r['group_id'],'vote_counts':json.dumps(v),'probabilities':json.dumps(prob)})
class Correction(nn.Module):
 def __init__(self,mode,width,drop):
  super().__init__();self.mode=mode
  self.a=nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,width),nn.GELU())
  self.v=nn.Sequential(nn.LayerNorm(1416),nn.Linear(1416,width),nn.GELU())
  self.pool=nn.Linear(width*2,1)
  self.head=nn.Sequential(nn.LayerNorm(width*6+6),nn.Linear(width*6+6,width*2),nn.GELU(),nn.Dropout(drop),nn.Linear(width*2,6))
  nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
 def forward(self,a,v,base):
  if self.mode=='audio':v=torch.zeros_like(v)
  if self.mode=='face':a=torch.zeros_like(a)
  h=torch.cat([self.a(a),self.v(v)],-1)
  pooled=(h*self.pool(h).softmax(1)).sum(1)
  x=torch.cat([pooled,h.std(1,correction=0),h.amax(1),base],-1)
  return base+self.head(x)
class Expanded(nn.Module):
 def __init__(self,saved,drop,mode):
  super().__init__();self.mode=mode
  self.net=FusionNet(6144,5773,6,saved['dims'][3],architecture='cross_global',dropout=drop)
  state=self.net.state_dict();orig=saved['model']
  for k in state:
   if state[k].shape==orig[k].shape:state[k]=orig[k].clone()
   elif k=='audio.0.weight':state[k].zero_();state[k][:,:4096]=orig[k]
   elif k=='visual.0.weight':state[k].zero_();state[k][:,:4357]=orig[k]
   else:raise ValueError(k)
  self.net.load_state_dict(state)
 def forward(self,a,v,newa,newv):
  if self.mode=='audio':newv=torch.zeros_like(newv)
  if self.mode=='face':newa=torch.zeros_like(newa)
  return self.net(torch.cat([a,newa],-1),torch.cat([v,newv],-1))
def predict(model,cfg,arr,base):
 a,v,nv,na,y=arr;probs=[]
 with torch.inference_mode():
  for off in range(0,len(a),128):
   sl=slice(off,off+128)
   z=model(na[sl],nv[sl],base[sl]) if cfg['kind']=='correction' else model(a[sl],v[sl],na[sl],nv[sl])
   probs.append(z.softmax(-1))
 return torch.cat(probs)
def main():
 OUT.mkdir(exist_ok=False)
 tr,train=load('train');vr,val=load('val');a,v,nv,na,y=train
 q=y/y.sum(-1,keepdim=True);u=(y==y.max(-1,keepdim=True).values).sum(-1)==1;hard=F.one_hot(y.argmax(-1),6).float()
 saved=torch.load(R/'runs/crema_transfer_20261209/hicmae_full_cross_global_s37/best.pt',map_location='cpu',weights_only=True)
 teachers=[]
 for seed in [13,37,71]:
  state=torch.load(R/f'runs/crema_transfer_20261209/hicmae_full_cross_global_s{seed}/best.pt',map_location='cpu',weights_only=True)
  m=FusionNet(*state['dims'],architecture=state['architecture']).cuda().eval();m.load_state_dict(state['model']);teachers.append(m)
 def teacher(arr):
  a,v=arr[:2];probs=[]
  with torch.inference_mode():
   for off in range(0,len(a),128):probs.append(torch.stack([m(a[off:off+128],v[off:off+128]).softmax(-1) for m in teachers]).mean(0))
  return torch.cat(probs).clamp_min(1e-8).log()
 bt,bv=teacher(train),teacher(val)
 del teachers
 print('BASE_ENSEMBLE_VALIDATION',score(bv.softmax(-1),val[-1]),flush=True)
 configs=[]
 for mode in ['both','audio','face']:
  for hardfrac in [.3,.7]:configs.append({'kind':'correction','mode':mode,'hard':hardfrac,'drop':.5,'width':128,'lr':3e-4,'epochs':35})
 for mode in ['both','audio','face']:
  for hardfrac in [.0,.4]:configs.append({'kind':'expanded','mode':mode,'hard':hardfrac,'drop':.5,'width':192,'lr':1e-4,'epochs':25})
 dump(OUT/'protocol.json',{'configs':configs,'selection':'highest validation unique-top accuracy, then CE; test withheld until locked','seed':37,'external_audio':'MSP-Podcast emotion-pretrained; CC-BY-NC-SA-4.0','native_face':'true8 frames at260px from original videos','frozen_baseline_ensemble':score(bv.softmax(-1),val[-1]),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
 records=[]
 for i,cfg in enumerate(configs):
  torch.manual_seed(37);np.random.seed(37)
  model=(Correction(cfg['mode'],128,cfg['drop']) if cfg['kind']=='correction' else Expanded(saved,cfg['drop'],cfg['mode'])).cuda()
  opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=.05)
  schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg['epochs'],eta_min=cfg['lr']*.1)
  target=torch.where(u[:,None],(1-cfg['hard'])*q+cfg['hard']*hard,q)
  best=(-1,float('inf'));history=[];start=time.monotonic()
  for epoch in range(cfg['epochs']+1):
   if epoch:
    model.train();order=torch.randperm(len(a),device='cuda')
    for off in range(0,len(a),64):
     ids=order[off:off+64];opt.zero_grad(set_to_none=True)
     z=model(na[ids],nv[ids],bt[ids]) if cfg['kind']=='correction' else model(a[ids],v[ids],na[ids],nv[ids])
     loss=-(target[ids]*z.log_softmax(-1)).sum(-1).mean()
     loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
    schedule.step()
   model.eval();p=predict(model,cfg,val,bv);met=score(p,val[-1]);history.append({'epoch':epoch,**met})
   if (met['accuracy'],-met['ce'])>(best[0],-best[1]):
    best=(met['accuracy'],met['ce']);bestmet=met;bestep=epoch
    torch.save({'config':cfg,'model':model.state_dict(),'epoch':epoch},OUT/f'model_{i:02d}.pt');save_preds(OUT/f'val_{i:02d}.csv',vr,p,val[-1])
   if epoch%10==0:print('run',i,'epoch',epoch,met,'best',best,flush=True)
  records.append({'id':i,'config':cfg,'best':bestmet,'epoch':bestep,'seconds':time.monotonic()-start});dump(OUT/f'history_{i:02d}.json',history);dump(OUT/'validation_candidates.json',records)
  print('CANDIDATE_COMPLETE',records[-1],flush=True)
 print('V3_VALIDATION_COMPLETE',flush=True)
if __name__=='__main__':main()
