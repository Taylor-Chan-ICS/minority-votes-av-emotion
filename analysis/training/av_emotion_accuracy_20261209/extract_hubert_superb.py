"""Pinned HuBERT SUPERB IEMOCAP downstream representation; no target labels used."""
import concurrent.futures,json,time,sys,hashlib
import numpy as np,torch
from transformers import HubertForSequenceClassification,AutoFeatureExtractor
from extract_wavlm_large import R,decode
from pathlib import Path
D=R/'models/ser/hubert_superb_large';C=R/'cache/crema_hubert_superb'
torch.set_num_threads(2)

def main():
 splits=sys.argv[1:] or ['train','val']
 if not (D/'provenance.json').is_file(): raise FileNotFoundError(D/'provenance.json')
 C.mkdir(parents=True,exist_ok=True);rows=[r for r in json.load(open(R/'manifests/crema_d.json'))['samples'] if r['split'] in splits and not (C/(r['clip_id']+'.npz')).exists()]
 m=HubertForSequenceClassification.from_pretrained(str(D),local_files_only=True).cuda().eval();processor=AutoFeatureExtractor.from_pretrained(str(D),local_files_only=True)
 stride,field=1,1
 for k,s in zip(m.config.conv_kernel,m.config.conv_stride):field+=(k-1)*stride;stride*=s
 start=time.monotonic()
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex,torch.inference_mode():
  it=ex.map(decode,rows)
  for off in range(0,len(rows),6):
   batch=[next(it) for _ in range(min(6,len(rows)-off))]
   inputs=processor([x[1] for x in batch],sampling_rate=16000,padding=True,return_attention_mask=True,return_tensors='pt').to('cuda')
   with torch.autocast('cuda',dtype=torch.float16):
    states=m.hubert(**inputs,output_hidden_states=True).hidden_states
    weighted=sum(w*h for w,h in zip(m.layer_weights.softmax(-1),states));projected=m.projector(weighted)
   for j,(r,w) in enumerate(batch):
    n=(len(w)-field)//stride+1;centers=torch.arange(n,device='cuda')*stride+(field-1)/2;edges=np.linspace(0,len(w),9);chunks=[]
    for h in [states[8],states[16],states[24],projected]:
     pooled=[]
     for lo,hi in zip(edges[:-1],edges[1:]):
      ids=(centers>=lo)&(centers<hi)
      if not ids.any():ids[(centers-(lo+hi)/2).abs().argmin()]=True
      pooled.append(h[j,:n][ids].float().mean(0))
     chunks.append(torch.stack(pooled))
    logits=m.classifier(chunks[-1]);features=torch.cat(chunks+[logits],-1).cpu().numpy()
    np.savez_compressed(C/(r['clip_id']+'.npz'),audio_seq=features)
   if off%240==0:print('HUBERT_SUPERB_FEATURES',off+len(batch),len(rows),'seconds',round(time.monotonic()-start,1),flush=True)
 report=dict(source=json.load(open(D/'provenance.json')),features='hidden8/16/24 x1024 + IEMOCAP layer-weighted projection256 +4 logits',dimensions=3332,windows=8,splits=splits,new_rows=len(rows),seconds=time.monotonic()-start)
 (C/('report_'+'_'.join(splits)+'.json')).write_text(json.dumps(report,indent=2));print('HUBERT_FEATURES_COMPLETE',flush=True)
if __name__=='__main__':main()
