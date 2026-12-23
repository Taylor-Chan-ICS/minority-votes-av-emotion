"""Local, strictly loaded implementation of the audited Odyssey2024 baseline."""
import concurrent.futures,json,time,sys
from pathlib import Path
import torch,numpy as np
from torch import nn
from transformers import WavLMModel,WavLMConfig
from extract_wavlm_large import R,decode,D as BASE
D=R/'models/ser/odyssey_categorical';C=R/'cache/crema_odyssey_categorical'
torch.set_num_threads(2)

class Pool(nn.Module):
 def __init__(self):
  super().__init__();self.sap_linear=nn.Linear(1024,1024);self.attention=nn.Parameter(torch.empty(1024,1))
 def forward(self,h,lengths):
  out=[]
  for row,n in zip(h,lengths):
   row=row[:n][None];weights=(torch.tanh(self.sap_linear(row))@self.attention).softmax(1);mu=(row*weights).sum(1);std=((row.square()*weights).sum(1)-mu.square()).clamp_min(1e-5).sqrt();out.append(torch.cat([mu,std],-1)[0])
  return torch.stack(out)

class Regression(nn.Module):
 def __init__(self):
  super().__init__();self.fc=nn.ModuleList([nn.Sequential(nn.Linear(2048,1024),nn.LayerNorm(1024),nn.ReLU(),nn.Dropout(.5))]);self.out=nn.Sequential(nn.Linear(1024,8));self.inp_drop=nn.Dropout(.5)
 def representation(self,x):
  x=self.inp_drop(x)
  for f in self.fc:x=f(x)
  return x

class Model(nn.Module):
 def __init__(self):
  super().__init__();self.ssl_model=WavLMModel(WavLMConfig.from_pretrained(str(BASE),local_files_only=True));self.pool_model=Pool();self.ser_model=Regression()

def make():
 m=Model();state=torch.load(D/'pytorch_model.bin',map_location='cpu',weights_only=True);m.load_state_dict(state,strict=True);return m.cuda().eval()

def main():
 splits=sys.argv[1:] or ['train','val']
 if not (D/'provenance.json').is_file(): raise FileNotFoundError(D/'provenance.json')
 C.mkdir(parents=True,exist_ok=True);rows=[r for r in json.load(open(R/'manifests/crema_d.json'))['samples'] if r['split'] in splits and not (C/(r['clip_id']+'.npz')).exists()]
 m=make();config=json.load(open(D/'config.json'));stride,field=1,1
 for k,s in zip(m.ssl_model.config.conv_kernel,m.ssl_model.config.conv_stride):field+=(k-1)*stride;stride*=s
 start=time.monotonic()
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex,torch.inference_mode():
  it=ex.map(decode,rows)
  for off in range(0,len(rows),6):
   batch=[next(it) for _ in range(min(6,len(rows)-off))];waves=[(w-config['mean'])/(config['std']+1e-6) for _,w in batch];lengths=[len(w) for w in waves];n=max(lengths);values=torch.tensor(np.stack([np.pad(w,(0,n-len(w))) for w in waves]),device='cuda');mask=torch.arange(n,device='cuda')[None]<torch.tensor(lengths,device='cuda')[:,None]
   with torch.autocast('cuda',dtype=torch.float16):
    h=m.ssl_model(values,attention_mask=mask,output_hidden_states=True).hidden_states
    pool_lengths=[min(h[-1].shape[1],(length-1)//320+1) for length in lengths]
    global_repr=m.ser_model.representation(m.pool_model(h[-1],pool_lengths));logits=m.ser_model.out(global_repr)
   for j,(r,w) in enumerate(batch):
    length=(len(w)-field)//stride+1;centers=np.arange(length)*stride+(field-1)/2;window=np.minimum((centers/len(w)*8).astype('int64'),7);parts=[]
    for state in [h[12],h[24]]:
     pooled=[]
     for k in range(8):
      ids=np.where(window==k)[0]
      if not len(ids):ids=np.array([int(np.abs(window-k).argmin())])
      pooled.append(state[j,:length][torch.as_tensor(ids,device='cuda')].float().mean(0))
     parts.append(torch.stack(pooled))
    seq=torch.cat(parts+[global_repr[j].float()[None].expand(8,-1),logits[j].float()[None].expand(8,-1)],-1).cpu().numpy();np.savez_compressed(C/(r['clip_id']+'.npz'),audio_seq=seq)
   if off%240==0:print('ODYSSEY_FEATURES',off+len(batch),len(rows),'seconds',round(time.monotonic()-start,1),flush=True)
 report=dict(source=json.load(open(D/'provenance.json')),normalization='global MSP-Podcast mean/std from pinned config, no waveform instance normalization',features='hidden12/24x1024 + utterance attentive-statistics head1024 +8categorical logits',dimensions=3080,splits=splits,new_rows=len(rows),seconds=time.monotonic()-start,strict_weights=True)
 (C/('report_'+'_'.join(splits)+'.json')).write_text(json.dumps(report,indent=2));print('ODYSSEY_EXTRACTION_COMPLETE',flush=True)
if __name__=='__main__':main()
